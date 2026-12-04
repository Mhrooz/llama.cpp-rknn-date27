#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rknn.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <iostream>
#include <sys/time.h>

static inline int64_t getCurrentTimeUs()
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec * 1000000 + tv.tv_usec;
}
static std::vector<std::string> split(const std::string &str, const std::string &pattern)
{
  std::vector<std::string> res;
  if (str == "")
    return res;
  std::string strs = str + pattern;
  size_t pos = strs.find(pattern);
  while (pos != strs.npos)
  {
    std::string temp = strs.substr(0, pos);
    res.push_back(temp);
    strs = strs.substr(pos + 1, strs.size());
    pos = strs.find(pattern);
  }
  return res;
}

void ggml_log_callback_default(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

// This is a simple model with two tensors a and b
struct simple_model {
    struct ggml_tensor * a;
    struct ggml_tensor * b;

    // the backend to perform the computation (CPU, CUDA, METAL)
    ggml_backend_t backend = NULL;

    // the backend buffer to storage the tensors data of a and b
    ggml_backend_buffer_t buffer;

    // the context to define the tensor information (dimensions, size, memory address)
    struct ggml_context * ctx;
};


// initialize the tensors of the model in this case two matrices 2x2
void load_model(simple_model & model, float* a, float * b, int rows_A, int cols_A, int rows_B, int cols_B, int num_threads = 3) {
    ggml_log_set(ggml_log_callback_default, nullptr);

    // initialize the backend
#ifdef GGML_USE_CUDA
    fprintf(stderr, "%s: using CUDA backend\n", __func__);
    model.backend = ggml_backend_cuda_init(0); // init device 0
    if (!model.backend) {
        fprintf(stderr, "%s: ggml_backend_cuda_init() failed\n", __func__);
    }
#endif

#ifdef GGML_USE_METAL
    fprintf(stderr, "%s: using Metal backend\n", __func__);
    model.backend = ggml_backend_metal_init();
    if (!model.backend) {
        fprintf(stderr, "%s: ggml_backend_metal_init() failed\n", __func__);
    }
#endif

    // try RKNN backend
    if (!model.backend) {
        model.backend = ggml_backend_rknn_init();
        if (model.backend) {
            fprintf(stderr, "%s: using RKNN backend\n", __func__);
            // MUST call this to initialize rknn_threads and timer in the context;
            // the context is malloc'd (not new), so default member values are NOT set.
            ggml_backend_rknn_set_n_threads(model.backend, num_threads);
        } else {
            fprintf(stderr, "%s: ggml_backend_rknn_init() failed, falling back to CPU\n", __func__);
        }
    }

    // if there aren't GPU Backends fallback to CPU backend
    if (!model.backend) {
        model.backend = ggml_backend_cpu_init();
    }


    size_t ctx_size = 0;
    {
        ctx_size += rows_A * cols_A * ggml_type_size(GGML_TYPE_F16); // tensor a
        ctx_size += rows_B * cols_B * ggml_type_size(GGML_TYPE_F16); // tensor b
        ctx_size += 2 * ggml_tensor_overhead(); // tensors
        ctx_size += ggml_graph_overhead(); // compute graph
        ctx_size += 1024000; // some overhead
    }
    int num_tensors = 2;
    struct ggml_init_params params {
            /*.mem_size   =*/ ggml_tensor_overhead() * num_tensors + 2048000,
            /*.mem_size   =*/ // ctx_size,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
    };

    size_t a_size = rows_A * cols_A;
    size_t b_size = rows_B * cols_B;

    // src0 (weight): F16  — RKNN backend expects GGML_TYPE_F16
    // src1 (input):  F32  — RKNN backend expects GGML_TYPE_F32
    ggml_fp16_t* a_fp16 = new ggml_fp16_t[a_size];
    for(size_t i = 0; i < a_size; i++){
        a_fp16[i] = ggml_fp32_to_fp16(a[i]);
    }

    // create context
    model.ctx = ggml_init(params);

    // model.a = weight (F16/src0), model.b = input (F32/src1)
    model.a = ggml_new_tensor_2d(model.ctx, GGML_TYPE_F16, cols_A, rows_A);
    model.b = ggml_new_tensor_2d(model.ctx, GGML_TYPE_F32, cols_B, rows_B);

    // create a backend buffer (backend memory) and alloc the tensors from the context
    model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, model.backend);

    // load data from cpu memory to backend buffer
    ggml_backend_tensor_set(model.a, a_fp16, 0, ggml_nbytes(model.a));
    // b is already float*, load directly as F32
    ggml_backend_tensor_set(model.b, b, 0, ggml_nbytes(model.b));
}

// build the compute graph to perform a matrix multiplication
struct ggml_cgraph * build_graph(const simple_model& model) {
    static size_t buf_size = ggml_tensor_overhead()*GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead() ;
    static std::vector<uint8_t> buf(buf_size);

    struct ggml_init_params params0 = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ buf.data(),
        /*.no_alloc   =*/ true, // the tensors will be allocated later by ggml_allocr_alloc_graph()
    };

    // create a temporally context to build the graph
    struct ggml_context * ctx0 = ggml_init(params0);

    struct ggml_cgraph  * gf = ggml_new_graph(ctx0);

    // result = a*b^T
    struct ggml_tensor * result = ggml_mul_mat(ctx0, model.a, model.b);
    ggml_set_name(result, "ffn_up-1");

    // build operations nodes
    ggml_build_forward_expand(gf, result);

    // delete the temporally context used to build the graph
    ggml_free(ctx0);
    return gf;
}

// compute with backend
struct ggml_tensor * compute(const simple_model & model, ggml_gallocr_t allocr, int64_t & time_usage, int n_threads ) {
    // reset the allocator to free all the memory allocated during the previous inference

    struct ggml_cgraph * gf = build_graph(model);

    // allocate tensors
    ggml_gallocr_alloc_graph(allocr, gf);

    // int n_threads = 3; // number of threads to perform some operations with multi-threading

    if (ggml_backend_is_cpu(model.backend)) {
        ggml_backend_cpu_set_n_threads(model.backend, n_threads);
    }
    int64_t start_us = getCurrentTimeUs();
    ggml_backend_graph_compute(model.backend, gf);
    int64_t elapse_us = getCurrentTimeUs() - start_us;
    time_usage = elapse_us;


    // in this case, the output tensor is the last one in the graph
    return ggml_graph_node(gf, -1);
}

static void print_usage(char *argv[]){
    printf("Usage: \n%s <matmul_type> <M,K,N> <print_result> <loop_circle> <random_buffer_flag> <num_threads>", argv[0]);
    printf("\tmatmul_type = 1: FLOAT16_MM_FLOAT16_TO_FLOAT32\n");
    printf("\tmatmul_type = 2: INT8_MM_INT8_TO_INT32\n");
    //printf("\tmatmul_type = 4: FLOAT16_MM_FLOAT16_TO_FLOAT16\n");
    //printf("\tmatmul_type = 7: FLOAT16_MM_INT4_TO_FLOAT32\n");
    //printf("\tmatmul_type = 10: INT4_MM_INT4_TO_INT16\n");
    printf("Example: A = [4,64], B = [64,32], int8 matmul test command as followed:\n");
    printf("%s 2 4,64,32\n", argv[0]);
}
template<typename T>
void generate_random_buffer(T *buffer, size_t size, std::vector<float> range)
{
    if (buffer == nullptr || size == 0)
    {
        return;
    }
    // 设置随机种子
    srand((unsigned)time(NULL));

    float min = range[0], max = range[1];
    for (size_t i = 0; i < size; ++i)
    {
        buffer[i] = static_cast<T>(min + (max - min) * (static_cast<double>(rand()) / RAND_MAX));
    }
}
template<typename T>
void generate_fixed_buffer(T *buffer, size_t size, std::vector<float> range)
{
    if (buffer == nullptr || size == 0) { return; }
    for (int i = 0; i < size; ++i) {
        buffer[i] = i%32;
    }
}


template<typename T>
void print_matrix(T * matrix, int row, int column){
    for(int i = 0 ; i < row ; i++){
        for(int j = 0 ; j < column ; j++){
            std::cout << matrix[i*column+ j] << ' ';
        }
        std::cout<<std::endl;
    }
    return;
}
int main(int argc, char *argv[]) {
    if(argc < 3){
        print_usage(argv);
        return -1;
    }
    ggml_time_init();
    int matmul_type = std::atoi(argv[1]);

    std::vector<std::string>MKN_strs = split(argv[2], ",");
    if(MKN_strs.size() != 3){
        fprintf(stderr, "MKN splited by # must be 3 number!\n");
        print_usage(argv);
        return -1;
    }
    int32_t M = std::atoi(MKN_strs[0].c_str());
    int32_t K = std::atoi(MKN_strs[1].c_str());
    int32_t N = std::atoi(MKN_strs[2].c_str());

    int print_result = 0;
    if(argc > 3) print_result = std::atoi(argv[3]);
    int loop_circle = 10;
    if(argc > 4) loop_circle = std::atoi(argv[4]);
    int random_flag = 1;
    if(argc > 5) random_flag = std::atoi(argv[5]);
    int num_threads = 3;
    if(argc > 6) num_threads = std::atoi(argv[6]);

    double average_us = 0;
    //for(int counter = 0 ; counter < loop_circle ; counter++){
        // initialize data of matrices to perform matrix multiplication
        // const int rows_A = 4, cols_A = 2;
    const int rows_A = M, cols_A = K;
    const int rows_B = K, cols_B = N;

    // initialize data of matrices to perform matrix multiplication

    void * matrix_A = malloc(M * K * sizeof(float));
    void * matrix_B = malloc(K * N * sizeof(float));

    if(random_flag == 1){
        generate_random_buffer(static_cast<float * >(matrix_A), M * K, {-32.f, 32.f});
        generate_random_buffer(static_cast<float * >(matrix_B), K * N, {-32.f, 32.f});
    }
    else{
        generate_fixed_buffer(static_cast<float * >(matrix_A), M * K, {-32.f, 32.f});
        generate_fixed_buffer(static_cast<float * >(matrix_B), K * N, {-32.f, 32.f});
    }

    float * float_matrix_A = static_cast<float*>(matrix_A);
    float * float_matrix_B = static_cast<float*>(matrix_B);

    if(print_result){
        print_matrix(static_cast<float*>(matrix_A), rows_A, cols_A);
        printf("\n");
        print_matrix(static_cast<float*>(matrix_B), rows_B, cols_B);
        printf("\n");
        for(int i = 0 ; i < rows_A; i++){

            for(int j = 0 ; j < cols_B ; j++){
                float rlt = 0;
                for(int k = 0 ; k < rows_A ; k++){
                    rlt += static_cast<float*>(matrix_A)[i * cols_A + k] * static_cast<float*>(matrix_B)[j * cols_A + k];
                    //std::cout << static_cast<float*>(matrix_A)[i * rows_A + k]<< '*'<<  static_cast<float*>(matrix_B)[j * rows_A + k]<< std::endl;
                }
                std::cout << rlt <<' ';
            }
            std::cout<< '\n';
        }
    }


    simple_model model;
    load_model(model, float_matrix_A, float_matrix_B, rows_A, cols_A, cols_B, rows_B, num_threads);

    // calculate the temporaly memory required to compute
    ggml_gallocr_t allocr = NULL;

    {
        allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend));

        // create the worst case graph for memory usage estimation
        struct ggml_cgraph * gf = build_graph(model);
        ggml_gallocr_reserve(allocr, gf);
        size_t mem_size = ggml_gallocr_get_buffer_size(allocr, 0);

        fprintf(stderr, "%s: compute buffer size: %.4f KB\n", __func__, mem_size/1024.0);
    }

    struct ggml_tensor * result = nullptr;

    int64_t time_usage = 0;
    // perform computation
    int64_t sum_time = 0;
    for ( size_t times = 0 ; times < loop_circle; times++){
        result = compute(model, allocr, time_usage, num_threads);
        if(times != 0)
            sum_time += time_usage;
                // average_us /= counter + 1;
        std::cout<< times << " " <<time_usage<< " us\n";
    }
    average_us = sum_time / (double)(loop_circle - 1);

    std::cout<< M << " " <<K<< " " <<' ' << N <<'\n';

    // create a array to print result
    std::vector<float> out_data(ggml_nelements(result));

    // bring the data from the backend memory
    ggml_backend_tensor_get(result, out_data.data(), 0, ggml_nbytes(result));


    // expected result:
    // [ 60.00 55.00 50.00 110.00
    //  90.00 54.00 54.00 126.00
    //  42.00 29.00 28.00 64.00 ]

    if(print_result){
        printf("mul mat (%d x %d) (transposed result):\n[", (int) result->ne[0], (int) result->ne[1]);
        for (int j = 0; j < result->ne[1] /* rows */; j++) {
            if (j > 0) {
                printf("\n");
            }

            for (int i = 0; i < result->ne[0] /* cols */; i++) {
                printf(" %.2f", out_data[j * result->ne[0] + i]);
            }
        }
        printf(" ]\n");
    }

    // release backend memory used for computation
    ggml_gallocr_free(allocr);

    // free memory
    ggml_free(model.ctx);

    // release backend memory and free backend
    ggml_backend_buffer_free(model.buffer);
    ggml_backend_free(model.backend);
    free(matrix_A);
    free(matrix_B);
    // }
    long long operation_counter = M * K ;
    float average_gflops = (double)operation_counter * 2.f / (average_us * 1000.f) * N;
    printf("Average GFLOPS = %.2f\n",  (double)operation_counter * 2.f / (average_us * 1000.f) * N);
    printf("average time: %.2f ms\n", average_us / 1000.f);
    FILE * fp;
    fp = fopen("rknn_cpu_llama_cpp_f16_f32.txt","a");
    fprintf(fp, "%d %d %d %d %.2f\n", M, K, N, matmul_type, average_gflops);

    return 0;
}
