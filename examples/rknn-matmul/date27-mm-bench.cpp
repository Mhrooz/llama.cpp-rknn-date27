#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rknn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char * kNodeName = "date27_mm_bench";

struct options {
    std::string backend;
    std::string weight_type;
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    int threads = 4;
    int warmups = 3;
    int runs = 20;
};

void usage(const char * program) {
    std::fprintf(
        stderr,
        "Usage: %s --backend cpu|npu --type f16|q8_0 --m M --k K --n N "
        "[--threads 4] [--warmups 3] [--runs 20]\n",
        program);
}

options parse_options(int argc, char ** argv) {
    std::unordered_map<std::string, std::string> values;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) {
            throw std::runtime_error("missing value for " + std::string(argv[i]));
        }
        values[argv[i]] = argv[i + 1];
    }

    options result;
    result.backend = values["--backend"];
    result.weight_type = values["--type"];
    result.m = std::stoll(values["--m"]);
    result.k = std::stoll(values["--k"]);
    result.n = std::stoll(values["--n"]);
    if (values.count("--threads")) {
        result.threads = std::stoi(values["--threads"]);
    }
    if (values.count("--warmups")) {
        result.warmups = std::stoi(values["--warmups"]);
    }
    if (values.count("--runs")) {
        result.runs = std::stoi(values["--runs"]);
    }

    if ((result.backend != "cpu" && result.backend != "npu") ||
        (result.weight_type != "f16" && result.weight_type != "q8_0") ||
        result.m <= 0 || result.k <= 0 || result.n <= 0 || result.threads <= 0 ||
        result.warmups < 1 || result.runs < 1) {
        throw std::runtime_error("invalid arguments");
    }
    if (result.weight_type == "q8_0" && result.k % 32 != 0) {
        throw std::runtime_error("Q8_0 requires K to be divisible by 32");
    }
    return result;
}

float deterministic_value(uint64_t index, uint64_t salt) {
    uint64_t value = index * 6364136223846793005ULL + salt * 1442695040888963407ULL;
    value ^= value >> 33;
    const int centered = static_cast<int>(value % 2001ULL) - 1000;
    return static_cast<float>(centered) / 8000.0f;
}

void set_weight_data(ggml_tensor * tensor, const options & opts) {
    const size_t elements = static_cast<size_t>(opts.m * opts.k);
    if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> packed(elements);
        for (size_t i = 0; i < elements; ++i) {
            packed[i] = ggml_fp32_to_fp16(deterministic_value(i, 17));
        }
        ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size() * sizeof(packed[0]));
        return;
    }

    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, opts.k);
    std::vector<uint8_t> packed(row_bytes * static_cast<size_t>(opts.m));
    std::vector<float> row(static_cast<size_t>(opts.k));
    for (int64_t m = 0; m < opts.m; ++m) {
        for (int64_t k = 0; k < opts.k; ++k) {
            row[static_cast<size_t>(k)] = deterministic_value(
                static_cast<uint64_t>(m * opts.k + k), 17);
        }
        const size_t written = ggml_quantize_chunk(
            GGML_TYPE_Q8_0, row.data(), packed.data() + static_cast<size_t>(m) * row_bytes,
            0, 1, opts.k, nullptr);
        if (written != row_bytes) {
            throw std::runtime_error("unexpected Q8_0 row size");
        }
    }
    ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
}

void set_input_data(ggml_tensor * tensor, const options & opts) {
    const size_t elements = static_cast<size_t>(opts.k * opts.n);
    std::vector<float> input(elements);
    for (size_t i = 0; i < elements; ++i) {
        input[i] = deterministic_value(i, 29);
    }
    ggml_backend_tensor_set(tensor, input.data(), 0, input.size() * sizeof(input[0]));
}

double sample_variance(const std::vector<double> & values, double mean) {
    if (values.size() < 2) {
        return 0.0;
    }
    double sum = 0.0;
    for (double value : values) {
        const double delta = value - mean;
        sum += delta * delta;
    }
    return sum / static_cast<double>(values.size() - 1);
}

void check_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string("ggml_backend_graph_compute failed: ") + ggml_status_to_string(status));
    }
    ggml_backend_synchronize(backend);
}

} // namespace

int main(int argc, char ** argv) {
    options opts;
    try {
        opts = parse_options(argc, argv);
    } catch (const std::exception & error) {
        usage(argv[0]);
        std::fprintf(stderr, "date27-mm-bench: %s\n", error.what());
        return 2;
    }

    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    try {
        backend = opts.backend == "cpu" ? ggml_backend_cpu_init() : ggml_backend_rknn_init();
        if (backend == nullptr) {
            throw std::runtime_error("backend initialization failed");
        }
        if (opts.backend == "cpu") {
            ggml_backend_cpu_set_n_threads(backend, opts.threads);
        } else {
            ggml_backend_rknn_set_n_threads(backend, opts.threads);
        }

        const size_t graph_size = 8;
        ggml_init_params params = {
            ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(graph_size, false),
            nullptr,
            true,
        };
        ctx = ggml_init(params);
        if (ctx == nullptr) {
            throw std::runtime_error("ggml context initialization failed");
        }

        const ggml_type type = opts.weight_type == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, opts.k, opts.m);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, opts.k, opts.n);
        ggml_tensor * output = ggml_mul_mat(ctx, weight, input);
        ggml_set_name(weight, "date27_mm_weight");
        ggml_set_name(input, "date27_mm_input");
        ggml_set_name(output, kNodeName);

        ggml_cgraph * graph = ggml_new_graph_custom(ctx, graph_size, false);
        ggml_build_forward_expand(graph, output);

        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buffer == nullptr) {
            throw std::runtime_error("backend tensor allocation failed");
        }
        set_weight_data(weight, opts);
        set_input_data(input, opts);

        for (int i = 0; i < opts.warmups; ++i) {
            check_compute(backend, graph);
        }

        std::vector<double> times_us;
        times_us.reserve(static_cast<size_t>(opts.runs));
        for (int i = 0; i < opts.runs; ++i) {
            const auto start = std::chrono::steady_clock::now();
            check_compute(backend, graph);
            const auto stop = std::chrono::steady_clock::now();
            times_us.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
        }

        std::vector<float> result(static_cast<size_t>(ggml_nelements(output)));
        ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(result[0]));
        double checksum = 0.0;
        double l1_norm = 0.0;
        double l2_norm_sq = 0.0;
        bool finite = true;
        for (size_t i = 0; i < result.size(); ++i) {
            const double value = result[i];
            finite = finite && std::isfinite(value);
            checksum += value * static_cast<double>((i % 251) + 1);
            l1_norm += std::abs(value);
            l2_norm_sq += value * value;
        }

        const double mean = std::accumulate(times_us.begin(), times_us.end(), 0.0) /
                            static_cast<double>(times_us.size());
        const double variance = sample_variance(times_us, mean);
        const auto minmax = std::minmax_element(times_us.begin(), times_us.end());

        std::cout << std::setprecision(12);
        std::cout << "DATE27_MM_BENCH_JSON {"
                  << "\"backend\":\"" << opts.backend << "\","
                  << "\"weight_type\":\"" << opts.weight_type << "\","
                  << "\"m\":" << opts.m << ",\"k\":" << opts.k << ",\"n\":" << opts.n << ","
                  << "\"threads\":" << opts.threads << ","
                  << "\"warmups\":" << opts.warmups << ",\"runs\":" << opts.runs << ","
                  << "\"mean_us\":" << mean << ",\"variance_us2\":" << variance << ","
                  << "\"min_us\":" << *minmax.first << ",\"max_us\":" << *minmax.second << ","
                  << "\"finite\":" << (finite ? "true" : "false") << ","
                  << "\"checksum\":" << checksum << ",\"l1_norm\":" << l1_norm << ","
                  << "\"l2_norm\":" << std::sqrt(l2_norm_sq) << ",\"times_us\":[";
        for (size_t i = 0; i < times_us.size(); ++i) {
            if (i != 0) {
                std::cout << ',';
            }
            std::cout << times_us[i];
        }
        std::cout << "]}\n";
    } catch (const std::exception & error) {
        std::fprintf(stderr, "date27-mm-bench: %s\n", error.what());
        if (buffer != nullptr) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
        if (backend != nullptr) {
            ggml_backend_free(backend);
        }
        return 1;
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
