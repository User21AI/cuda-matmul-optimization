#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

#define BM 128
#define BN 128
#define BK 16
#define PAD 4

__global__ void matmul_s5(const float* __restrict__ A, const float* __restrict__ B,
                          float* __restrict__ C, int N) {
    __shared__ __align__(16) float As[BK][BM + PAD];
    __shared__ __align__(16) float Bs[BK][BN + PAD];

    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float c[8][8] = {};

    for (int k0 = 0; k0 < N; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid + i * 256;
            int m = idx / 4, kk = (idx % 4) * 4;
            float4 a = *(const float4*)&A[(size_t)(row0 + m) * N + k0 + kk];
            As[kk][m] = a.x;     As[kk + 1][m] = a.y;
            As[kk + 2][m] = a.z; As[kk + 3][m] = a.w;

            int k = idx / 32, n = (idx % 32) * 4;
            *(float4*)&Bs[k][n] = *(const float4*)&B[(size_t)(k0 + k) * N + col0 + n];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float4 a0 = *(float4*)&As[k][ty * 8], a1 = *(float4*)&As[k][ty * 8 + 4];
            float4 b0 = *(float4*)&Bs[k][tx * 8], b1 = *(float4*)&Bs[k][tx * 8 + 4];
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

            #pragma unroll
            for (int i = 0; i < 8; i++) {
                #pragma unroll
                for (int j = 0; j < 8; j++) c[i][j] += a[i] * b[j];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        #pragma unroll
        for (int j = 0; j < 8; j++)
            C[(size_t)(row0 + ty * 8 + i) * N + col0 + tx * 8 + j] = c[i][j];
    }
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 1024;
    if (N <= 0 || N % 128 != 0) { printf("N must be a multiple of 128\n"); return 1; }
    size_t count = (size_t)N * N, bytes = count * sizeof(float);

    std::vector<float> hA(count), hB(count), hC(count), hRef(count);
    for (size_t i = 0; i < count; i++) {
        hA[i] = (float)rand() / RAND_MAX - 0.5f;
        hB[i] = (float)rand() / RAND_MAX - 0.5f;
    }

    float *A, *B, *C, *Ref;
    cudaMalloc(&A, bytes); cudaMalloc(&B, bytes);
    cudaMalloc(&C, bytes); cudaMalloc(&Ref, bytes);
    cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice);

    cublasHandle_t h;
    cublasCreate(&h);
    float alpha = 1.0f, beta = 0.0f;
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    const int reps = 10;
    dim3 grid(N / BN, N / BM), block(16, 16);

    // best of 20 trials, returns ms per run
    auto best = [&](auto run) {
        float lowest = 1e30f, ms = 0;
        run();
        for (int t = 0; t < 20; t++) {
            cudaEventRecord(start);
            for (int r = 0; r < reps; r++) run();
            cudaEventRecord(stop); cudaEventSynchronize(stop);
            cudaEventElapsedTime(&ms, start, stop);
            lowest = fminf(lowest, ms / reps);
        }
        return lowest;
    };

    float ms5 = best([&] { matmul_s5<<<grid, block>>>(A, B, C, N); });
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    // cuBLAS is column-major, so B and A are swapped
    float msBlas = best([&] {
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, B, N, A, N, &beta, Ref, N);
    });

    cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(hRef.data(), Ref, bytes, cudaMemcpyDeviceToHost);

    float maxDiff = 0, maxRef = 0;
    size_t differing = 0, nonfinite = 0;
    for (size_t i = 0; i < count; i++) {
        if (!std::isfinite(hC[i]) || !std::isfinite(hRef[i])) { nonfinite++; continue; }
        if (hC[i] != hRef[i]) differing++;
        maxDiff = fmaxf(maxDiff, fabsf(hC[i] - hRef[i]));
        maxRef = fmaxf(maxRef, fabsf(hRef[i]));
    }

    double flops = 2.0 * N * N * N;
    bool pass = nonfinite == 0 && maxRef > 0 && maxDiff / maxRef < 1e-4f;
    printf("maxRef %.3f | maxDiff %.3e | differing %zu | nonfinite %zu\n",
           maxRef, maxDiff, differing, nonfinite);
    printf("N = %d | %s\n", N, pass ? "PASS" : "FAIL");
    printf("Stage 5: %.3f ms  %.2f GFLOPS  (%.1f%% of cuBLAS)\n",
           ms5, flops / ms5 / 1e6, 100.0 * msBlas / ms5);
    printf("cuBLAS : %.3f ms  %.2f GFLOPS\n", msBlas, flops / msBlas / 1e6);

    cublasDestroy(h);
    cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(Ref);
    return 0;
}
