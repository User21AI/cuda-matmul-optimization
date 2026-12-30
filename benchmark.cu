// All stages in one harness. Prints the README results table.
// Build: nvcc -O3 -arch=native benchmark.cu -o benchmark -lcublas
// Run:   ./benchmark
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

#define TILE_M 64
#define TILE_N 64
#define TILE_K 16
#define TM 4
#define TN 4
// threads per block = (TILE_M/TM) * (TILE_N/TN) = 16 * 16 = 256
#define THREADS_X (TILE_N / TN)   // 16
#define THREADS_Y (TILE_M / TM)   // 16

__global__ void matmul_regblock_kernel(const float *A, const float *B,
                                        float *C, int M, int N, int K) {
    __shared__ float As[TILE_M][TILE_K];
    __shared__ float Bs[TILE_K][TILE_N];

    int blockRow = blockIdx.y * TILE_M;
    int blockCol = blockIdx.x * TILE_N;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    int threadRow = threadIdx.y;                        // 0..15
    int threadCol = threadIdx.x;                         // 0..15

    // Per-thread accumulator, held in registers.
    float sum[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            sum[i][j] = 0.0f;

    int num_tiles = (K + TILE_K - 1) / TILE_K;

    for (int t = 0; t < num_tiles; ++t) {
        // ---- Cooperative load of As (TILE_M x TILE_K = 1024 elements) ----
        // 256 threads, 4 elements each.
        for (int i = 0; i < (TILE_M * TILE_K) / (THREADS_X * THREADS_Y); ++i) {
            int idx = tid + i * (THREADS_X * THREADS_Y);
            int r = idx / TILE_K;
            int c = idx % TILE_K;
            int g_row = blockRow + r;
            int g_col = t * TILE_K + c;
            As[r][c] = (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;
        }

        // ---- Cooperative load of Bs (TILE_K x TILE_N = 1024 elements) ----
        for (int i = 0; i < (TILE_K * TILE_N) / (THREADS_X * THREADS_Y); ++i) {
            int idx = tid + i * (THREADS_X * THREADS_Y);
            int r = idx / TILE_N;
            int c = idx % TILE_N;
            int g_row = t * TILE_K + r;
            int g_col = blockCol + c;
            Bs[r][c] = (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
        }

        __syncthreads();

        // ---- Compute phase: reuse register values across TM x TN block ----
        for (int kk = 0; kk < TILE_K; ++kk) {
            float aReg[TM];
            float bReg[TN];

            for (int i = 0; i < TM; ++i)
                aReg[i] = As[threadRow * TM + i][kk];
            for (int j = 0; j < TN; ++j)
                bReg[j] = Bs[kk][threadCol * TN + j];

            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    sum[i][j] += aReg[i] * bReg[j];
        }

        __syncthreads();
    }

    // ---- Write results back to global memory ----
    for (int i = 0; i < TM; ++i) {
        int g_row = blockRow + threadRow * TM + i;
        if (g_row >= M) continue;
        for (int j = 0; j < TN; ++j) {
            int g_col = blockCol + threadCol * TN + j;
            if (g_col < N) {
                C[g_row * N + g_col] = sum[i][j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2 tiled kernel, kept for benchmark comparison.
// ---------------------------------------------------------------------------
#define SIMPLE_TILE 16
__global__ void matmul_tiled_kernel(const float *A, const float *B, float *C,
                                     int M, int N, int K) {
    __shared__ float As[SIMPLE_TILE][SIMPLE_TILE];
    __shared__ float Bs[SIMPLE_TILE][SIMPLE_TILE];

    int row = blockIdx.y * SIMPLE_TILE + threadIdx.y;
    int col = blockIdx.x * SIMPLE_TILE + threadIdx.x;

    float sum = 0.0f;
    int num_tiles = (K + SIMPLE_TILE - 1) / SIMPLE_TILE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * SIMPLE_TILE + threadIdx.x;
        int b_row = t * SIMPLE_TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        for (int k = 0; k < SIMPLE_TILE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------------------------
// Stage 1 naive kernel, kept for benchmark comparison.
// ---------------------------------------------------------------------------
__global__ void matmul_naive_kernel(const float *A, const float *B, float *C,
                                     int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ---------------- Stage 4 (64x64 tile, 4x4 per thread) ----------------
#define V4_BM 64
#define V4_BN 64
#define V4_BK 8
#define V4_PAD 4

__global__ void __launch_bounds__(256)
sgemm_v4(const float* __restrict__ A, const float* __restrict__ B,
         float* __restrict__ C, int M, int N, int K)
{
    __shared__ __align__(16) float As[V4_BK][V4_BM + V4_PAD];
    __shared__ __align__(16) float Bs[V4_BK][V4_BN];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    A += (size_t)blockIdx.y * V4_BM * K;
    B += blockIdx.x * V4_BN;
    C += (size_t)blockIdx.y * V4_BM * N + blockIdx.x * V4_BN;

    const int a_row = tid / 2, a_col = (tid % 2) * 4;
    const int b_row = (tid - 128) / 16, b_col = ((tid - 128) % 16) * 4;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += V4_BK) {
        if (tid < 128) {
            float4 t = *reinterpret_cast<const float4*>(&A[(size_t)a_row * K + k0 + a_col]);
            As[a_col + 0][a_row] = t.x; As[a_col + 1][a_row] = t.y;
            As[a_col + 2][a_row] = t.z; As[a_col + 3][a_row] = t.w;
        } else {
            *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
                *reinterpret_cast<const float4*>(&B[(size_t)(k0 + b_row) * N + b_col]);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < V4_BK; ++k) {
            float4 a4 = *reinterpret_cast<float4*>(&As[k][ty * 4]);
            float4 b4 = *reinterpret_cast<float4*>(&Bs[k][tx * 4]);
            float a[4] = {a4.x, a4.y, a4.z, a4.w};
            float b[4] = {b4.x, b4.y, b4.z, b4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        *reinterpret_cast<float4*>(&C[(size_t)(ty * 4 + i) * N + tx * 4]) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
}

// ---------------- Stage 5 (128x128 tile, 8x8 per thread) ----------------
#define V5_BM 128
#define V5_BN 128
#define V5_BK 8
#define V5_PAD 4

// Block = 16x16 = 256 threads. Each thread owns an 8x8 output made of four 4x4 pieces:
// rows {ty*4..+3, 64+ty*4..+3} x cols {tx*4..+3, 64+tx*4..+3}.
// Splitting the 8 into two groups of 4 spaced 64 apart keeps the shared-memory float4 reads conflict-free.
__global__ void __launch_bounds__(256)
sgemm_v5(const float* __restrict__ A, const float* __restrict__ B,
         float* __restrict__ C, int M, int N, int K)
{
    __shared__ __align__(16) float As[V5_BK][V5_BM + V5_PAD];   // transposed: As[k][m]
    __shared__ __align__(16) float Bs[V5_BK][V5_BN];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;                        // 0..255

    A += (size_t)blockIdx.y * V5_BM * K;
    B += blockIdx.x * V5_BN;
    C += (size_t)blockIdx.y * V5_BM * N + blockIdx.x * V5_BN;

    // Every thread loads exactly one float4 of A (128x8 = 256 float4) and one of B (8x128 = 256 float4)
    const int a_row = tid / 2;            // 0..127
    const int a_col = (tid % 2) * 4;      // 0 or 4
    const int b_row = tid / 32;           // 0..7
    const int b_col = (tid % 32) * 4;     // 0..124

    float acc[8][8] = {};

    for (int k0 = 0; k0 < K; k0 += V5_BK) {
        float4 t = *reinterpret_cast<const float4*>(&A[(size_t)a_row * K + k0 + a_col]);
        As[a_col + 0][a_row] = t.x; As[a_col + 1][a_row] = t.y;
        As[a_col + 2][a_row] = t.z; As[a_col + 3][a_row] = t.w;
        *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
            *reinterpret_cast<const float4*>(&B[(size_t)(k0 + b_row) * N + b_col]);
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < V5_BK; ++k) {
            float4 a0 = *reinterpret_cast<float4*>(&As[k][ty * 4]);
            float4 a1 = *reinterpret_cast<float4*>(&As[k][ty * 4 + 64]);
            float4 b0 = *reinterpret_cast<float4*>(&Bs[k][tx * 4]);
            float4 b1 = *reinterpret_cast<float4*>(&Bs[k][tx * 4 + 64]);
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = (i / 4) * 64 + ty * 4 + (i % 4);
        *reinterpret_cast<float4*>(&C[(size_t)row * N + tx * 4]) =
            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4*>(&C[(size_t)row * N + tx * 4 + 64]) =
            make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    const int sizes[3] = {1024, 2048, 4096};
    const int WARMUP = 5, RUNS = 20, ROUNDS = 3, COUNT = 6;
    const char* names[COUNT] = {"1 Naive", "2 Tiling", "3 Register blocking",
                                "4 float4 (64x64)", "5 128x128, 8x8", "cuBLAS"};
    double result[COUNT][3] = {};

    cublasHandle_t handle; cublasCreate(&handle);
    const float alpha = 1.f, beta = 0.f;
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);

    for (int z = 0; z < 3; ++z) {
        int n = sizes[z];
        size_t count = (size_t)n * n, bytes = count * sizeof(float);
        std::vector<float> hA(count), hB(count), hC(count), hRef(count);
        for (auto& x : hA) x = (rand() / (float)RAND_MAX) - 0.5f;
        for (auto& x : hB) x = (rand() / (float)RAND_MAX) - 0.5f;

        float *dA, *dB, *dC, *dRef;
        CUDA_CHECK(cudaMalloc(&dA, bytes)); CUDA_CHECK(cudaMalloc(&dB, bytes));
        CUDA_CHECK(cudaMalloc(&dC, bytes)); CUDA_CHECK(cudaMalloc(&dRef, bytes));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

        dim3 block(16, 16);
        dim3 g16(n / 16, n / 16), g64(n / 64, n / 64), g128(n / 128, n / 128);

        auto run = [&](int which) {
            switch (which) {
                case 0: matmul_naive_kernel<<<g16, block>>>(dA, dB, dC, n, n, n); break;
                case 1: matmul_tiled_kernel<<<g16, block>>>(dA, dB, dC, n, n, n); break;
                case 2: matmul_regblock_kernel<<<g64, block>>>(dA, dB, dC, n, n, n); break;
                case 3: sgemm_v4<<<g64, block>>>(dA, dB, dC, n, n, n); break;
                case 4: sgemm_v5<<<g128, block>>>(dA, dB, dC, n, n, n); break;
                default: cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                     &alpha, dB, n, dA, n, &beta, dRef, n);
            }
        };

        // correctness: every stage against cuBLAS
        run(5);
        CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, bytes, cudaMemcpyDeviceToHost));
        for (int k = 0; k < 5; ++k) {
            CUDA_CHECK(cudaMemset(dC, 0, bytes));
            run(k);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
            float maxDiff = 0, maxRef = 0;
            size_t bad = 0;
            for (size_t i = 0; i < count; ++i) {
                if (!std::isfinite(hC[i]) || !std::isfinite(hRef[i])) { ++bad; continue; }
                maxDiff = fmaxf(maxDiff, fabsf(hC[i] - hRef[i]));
                maxRef = fmaxf(maxRef, fabsf(hRef[i]));
            }
            bool pass = bad == 0 && maxRef > 0 && maxDiff / maxRef < 1e-4f;
            printf("N=%d  %-20s %s\n", n, names[k], pass ? "PASS" : "FAIL");
            if (!pass) return 1;
        }

        // timing: 3 rounds, each the median of 20; keep the middle round
        for (int k = 0; k < COUNT; ++k) {
            printf("timing N=%d  %s ...\n", n, names[k]); fflush(stdout);
            std::vector<float> rounds;
            for (int r = 0; r < ROUNDS; ++r) {
                for (int i = 0; i < WARMUP; ++i) run(k);
                std::vector<float> t;
                for (int i = 0; i < RUNS; ++i) {
                    cudaEventRecord(s); run(k); cudaEventRecord(e);
                    cudaEventSynchronize(e);
                    float ms; cudaEventElapsedTime(&ms, s, e); t.push_back(ms);
                }
                rounds.push_back(median(t));
            }
            CUDA_CHECK(cudaGetLastError());
            result[k][z] = 2.0 * n * (double)n * n / (median(rounds) * 1e6);
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
    }

    printf("\n| Stage | 1024 | 2048 | 4096 |\n|---|---|---|---|\n");
    for (int k = 0; k < COUNT; ++k)
        printf("| %s | %.0f | %.0f | %.0f |\n", names[k], result[k][0], result[k][1], result[k][2]);
    printf("\nStage 5 vs cuBLAS: %.1f%% (1024), %.1f%% (2048), %.1f%% (4096)\n",
           100 * result[4][0] / result[5][0], 100 * result[4][1] / result[5][1],
           100 * result[4][2] / result[5][2]);
    cublasDestroy(handle);
    return 0;
}
