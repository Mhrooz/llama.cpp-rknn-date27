/**
 * bench-core-contention.cpp
 *
 * Directly benchmarks RKNN matmul performance under two scheduling scenarios,
 * bypassing the ggml backend to isolate pure NPU scheduling behaviour.
 *
 * Scenario A — 3 threads / 2 NPU cores (CORE_0 contested):
 *   thread 0 → CORE_0, handles cols [0,     N/3)
 *   thread 1 → CORE_1, handles cols [N/3,   2N/3)
 *   thread 2 → CORE_0, handles cols [2N/3,  N)     ← same core as thread 0 → contention
 *
 * Scenario B — 2 threads / 2 NPU cores (no contention):
 *   thread 0 → CORE_0, handles cols [0,   N/2)
 *   thread 1 → CORE_1, handles cols [N/2, N)
 *
 * Matrix layout (RKNN row-major convention):
 *   A : [M, K]  FP16  (activation, changes per token)
 *   B : [K, N_thread]  FP16  (weight slice, persistent)
 *   C : [M, N_thread]  FP32  (output slice)
 *
 * B_layout = 0 (normal row-major) — production code uses B_layout=1 (native)
 * but memory layout does not affect core scheduling.  Use B_layout=0 here for
 * simpler data initialisation so we measure pure scheduling overhead.
 *
 * Build (added to examples/rknn-matmul/CMakeLists.txt automatically):
 *   cmake preset arm64-linux-rknn-release
 *   cmake --build --target bench-core-contention -j4
 *
 * Environment overrides (all optional):
 *   bench_M          activation rows   (default: 1)
 *   bench_K          shared K dim      (default: 8192)
 *   bench_N          total output cols  (default: 1536 = lcm(2,3,16)*16)
 *   bench_warmup     warmup iterations  (default: 10)
 *   bench_runs       timed iterations   (default: 200)
 */

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "rknn_api.h"
#include "rknn_matmul_api.h"

// ─── helpers ─────────────────────────────────────────────────────────────────

static inline long long now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

// Simple FP32 → FP16 for ARM (uses __fp16 builtin, available on aarch64 GCC)
static void fp32_to_fp16(const float *src, uint16_t *dst, int n) {
    for (int i = 0; i < n; ++i) {
        // Use __fp16 cast — valid on aarch64 GCC/Clang
        __fp16 h = (__fp16)src[i];
        memcpy(&dst[i], &h, sizeof(uint16_t));
    }
}

// ─── per-thread state ─────────────────────────────────────────────────────────

struct ThreadJob {
    int          thread_idx;
    int          M, K, N;       // N is the column slice width this thread owns
    rknn_core_mask core_mask;

    // RKNN handles (created during setup())
    rknn_matmul_ctx    ctx;
    rknn_matmul_io_attr io_attr;
    rknn_tensor_mem   *mem_A = nullptr;
    rknn_tensor_mem   *mem_B = nullptr;
    rknn_tensor_mem   *mem_C = nullptr;

    // Output
    long long elapsed_us = 0;
};

// Create the rknn_matmul context for one thread, allocate NPU memory.
static void setup_job(ThreadJob &job) {
    rknn_matmul_info info;
    memset(&info, 0, sizeof(info));
    info.M        = job.M;
    info.K        = job.K;
    info.N        = job.N;
    info.type     = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
    info.B_layout = 0;   // normal row-major B
    info.AC_layout= 0;   // normal row-major A, C

    int ret = rknn_matmul_create(&job.ctx, &info, &job.io_attr);
    if (ret != 0) {
        fprintf(stderr, "[thread %d] rknn_matmul_create failed: %d\n", job.thread_idx, ret);
        abort();
    }

    // Pin to NPU core
    ret = rknn_matmul_set_core_mask(job.ctx, job.core_mask);
    if (ret != 0) {
        fprintf(stderr, "[thread %d] rknn_matmul_set_core_mask failed: %d\n", job.thread_idx, ret);
        abort();
    }

    // Allocate NPU-managed memory buffers
    job.mem_A = rknn_create_mem(job.ctx, job.io_attr.A.size);
    job.mem_B = rknn_create_mem(job.ctx, job.io_attr.B.size);
    job.mem_C = rknn_create_mem(job.ctx, job.io_attr.C.size);
    if (!job.mem_A || !job.mem_B || !job.mem_C) {
        fprintf(stderr, "[thread %d] rknn_create_mem failed\n", job.thread_idx);
        abort();
    }

    // Fill A and B with small random FP16 values
    // A : [M, K] row-major FP16
    {
        std::vector<float> tmp(job.M * job.K);
        for (int i = 0; i < (int)tmp.size(); ++i) tmp[i] = (float)(rand() % 100) * 0.01f;
        fp32_to_fp16(tmp.data(), (uint16_t *)job.mem_A->virt_addr, job.M * job.K);
    }
    // B : [K, N] row-major FP16
    {
        std::vector<float> tmp(job.K * job.N);
        for (int i = 0; i < (int)tmp.size(); ++i) tmp[i] = (float)(rand() % 100) * 0.01f;
        fp32_to_fp16(tmp.data(), (uint16_t *)job.mem_B->virt_addr, job.K * job.N);
    }

    // Bind buffers to context
    rknn_matmul_set_io_mem(job.ctx, job.mem_A, &job.io_attr.A);
    rknn_matmul_set_io_mem(job.ctx, job.mem_B, &job.io_attr.B);
    rknn_matmul_set_io_mem(job.ctx, job.mem_C, &job.io_attr.C);
}

// Destroy NPU memory and context for one thread.
static void teardown_job(ThreadJob &job) {
    if (job.mem_A) rknn_destroy_mem(job.ctx, job.mem_A);
    if (job.mem_B) rknn_destroy_mem(job.ctx, job.mem_B);
    if (job.mem_C) rknn_destroy_mem(job.ctx, job.mem_C);
    rknn_matmul_destroy(job.ctx);
}

// Thread function: warmup then timed runs.
static void run_job(ThreadJob *job, int warmup, int runs) {
    // Warmup
    for (int i = 0; i < warmup; ++i) {
        rknn_matmul_run(job->ctx);
    }

    long long t0 = now_us();
    for (int i = 0; i < runs; ++i) {
        rknn_matmul_run(job->ctx);
    }
    long long t1 = now_us();
    job->elapsed_us = t1 - t0;
}

// ─── scenario runner ─────────────────────────────────────────────────────────

struct ScenarioResult {
    const char *name;
    int         num_threads;
    long long   wall_us;      // wall-clock time including warmup
    long long   max_thread_us;// max thread timed elapsed (warmup excluded) — bottleneck latency
    long long   sum_thread_us;// sum of all thread timed elapsed
    double      gflops;       // GFLOP/s based on max_thread_us (= bottleneck)
};

static ScenarioResult run_scenario(
    const char *name,
    int         M, int K, int N_total,
    int         num_threads,
    int         num_npu_cores,   // used for core_mask = 1 << (t % num_npu_cores)
    int         warmup, int runs)
{
    printf("\n=== %s ===\n", name);
    printf("  M=%d K=%d N_total=%d  threads=%d  num_npu_cores (for mask)=%d\n",
           M, K, N_total, num_threads, num_npu_cores);

    // Divide N evenly across threads
    // Each thread gets a column slice of width slice_N
    int base_N = N_total / num_threads;

    std::vector<ThreadJob> jobs(num_threads);
    for (int t = 0; t < num_threads; ++t) {
        // Last thread picks up any remainder
        int slice_N = (t == num_threads - 1) ? (N_total - base_N * t) : base_N;

        jobs[t].thread_idx = t;
        jobs[t].M           = M;
        jobs[t].K           = K;
        jobs[t].N           = slice_N;
        jobs[t].core_mask   = (rknn_core_mask)(1 << (t % num_npu_cores));

        printf("  thread %d → N_slice=%d  core_mask=0x%x (CORE_%s)\n",
               t, slice_N, (int)jobs[t].core_mask,
               jobs[t].core_mask == 1 ? "0" :
               jobs[t].core_mask == 2 ? "1" :
               jobs[t].core_mask == 4 ? "2" : "?");

        setup_job(jobs[t]);
    }

    // Launch all threads simultaneously
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    long long wall_start = now_us();
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back(run_job, &jobs[t], warmup, runs);
    }
    for (auto &th : threads) th.join();
    long long wall_end = now_us();

    long long wall_us = wall_end - wall_start;
    long long sum_us  = 0;
    long long max_us  = 0;
    for (int t = 0; t < num_threads; ++t) {
        sum_us += jobs[t].elapsed_us;
        max_us  = std::max(max_us, jobs[t].elapsed_us);
    }

    // FLOPs: total work is 2*M*K*N_total (same for both scenarios)
    // Use max_thread_us as the bottleneck for throughput calculation
    double total_flops = 2.0 * M * K * (double)N_total;
    double gflops      = total_flops * runs / (max_us * 1e3);

    printf("  walltime (incl warmup): %.2f ms\n", wall_us / 1e3);
    printf("  timed runs avg/run (max thread, excl warmup): %.3f ms  → %.3f GFLOP/s\n",
           max_us / 1e3 / runs, gflops);
    printf("  sum of all threads   : %.2f ms / %d runs\n", sum_us / 1e3, runs);

    for (int t = 0; t < num_threads; ++t) {
        printf("    thread %d : %.2f ms / %d runs  (avg %.3f ms/run, core_mask=0x%x)\n",
               t, jobs[t].elapsed_us / 1e3, runs,
               jobs[t].elapsed_us / 1e3 / runs, (int)jobs[t].core_mask);
        teardown_job(jobs[t]);
    }

    ScenarioResult res;
    res.name           = name;
    res.num_threads    = num_threads;
    res.wall_us        = wall_us;
    res.max_thread_us  = max_us;
    res.sum_thread_us  = sum_us;
    res.gflops         = gflops;
    return res;
}

// ─── main ────────────────────────────────────────────────────────────────────

static int getenv_int(const char *key, int def) {
    const char *v = getenv(key);
    return v ? atoi(v) : def;
}

int main() {
    srand(42);

    int M      = getenv_int("bench_M",      1);
    int K      = getenv_int("bench_K",      8192);
    int N      = getenv_int("bench_N",      1536);
    int warmup = getenv_int("bench_warmup", 10);
    int runs   = getenv_int("bench_runs",   200);

    // N must be divisible by 96 = lcm(3 threads, 2 threads, 16 subN-alignment)
    // K must be divisible by 32
    const int N_align = 96;  // lcm(2, 3, 16)
    const int K_align = 32;
    if (N % N_align != 0) {
        N = ((N + N_align - 1) / N_align) * N_align;
        printf("NOTE: N rounded up to %d (must be divisible by %d = lcm(2,3,16))\n", N, N_align);
    }
    if (K % K_align != 0) {
        K = ((K + K_align - 1) / K_align) * K_align;
        printf("NOTE: K rounded up to %d (must be divisible by %d)\n", K, K_align);
    }

    printf("====================================================\n");
    printf(" bench-core-contention\n");
    printf("====================================================\n");
    printf(" Matrix   : A[%d,%d] x B[%d,%d] = C[%d,%d]\n", M, K, K, N, M, N);
    printf(" Warmup   : %d   Runs: %d\n", warmup, runs);
    printf("====================================================\n");

    // ── Scenario A: 3 threads, 2 NPU cores ──────────────────────────────────
    // thread 0 → CORE_0 (mask 0x1),  N/3 cols
    // thread 1 → CORE_1 (mask 0x2),  N/3 cols
    // thread 2 → CORE_0 (mask 0x1),  N/3 cols   ← CORE_0 contention
    ScenarioResult resA = run_scenario(
        "Scenario A: 3 threads, 2 cores (CORE_0 contested by threads 0 and 2)",
        M, K, N,
        /*num_threads=*/3, /*num_npu_cores=*/2,
        warmup, runs);

    // ── Scenario B: 2 threads, 2 NPU cores ──────────────────────────────────
    // thread 0 → CORE_0 (mask 0x1),  N/2 cols
    // thread 1 → CORE_1 (mask 0x2),  N/2 cols   ← no contention
    ScenarioResult resB = run_scenario(
        "Scenario B: 2 threads, 2 cores (no contention)",
        M, K, N,
        /*num_threads=*/2, /*num_npu_cores=*/2,
        warmup, runs);

    // ── Summary ──────────────────────────────────────────────────────────────
    printf("\n====================================================\n");
    printf(" SUMMARY  (M=%d K=%d N=%d  runs=%d)\n", M, K, N, runs);
    printf("====================================================\n");
    printf(" %-52s  avg/run    GFLOP/s\n", "Scenario");
    printf(" %-52s  %.3f ms   %.3f\n",
           resA.name,
           resA.max_thread_us / 1e3 / runs,
           resA.gflops);
    printf(" %-52s  %.3f ms   %.3f\n",
           resB.name,
           resB.max_thread_us / 1e3 / runs,
           resB.gflops);
    printf("----------------------------------------------------\n");

    if (resB.max_thread_us > 0) {
        double overhead_pct = ((double)resA.max_thread_us / resB.max_thread_us - 1.0) * 100.0;
        if (overhead_pct > 0) {
            printf(" Scenario A is %.1f%% SLOWER than Scenario B (contention overhead)\n",
                   overhead_pct);
        } else {
            printf(" Scenario A is %.1f%% FASTER than Scenario B\n", -overhead_pct);
        }
    }
    printf("====================================================\n\n");

    return 0;
}
