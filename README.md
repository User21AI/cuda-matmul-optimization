# CUDA SGEMM from scratch

Step-by-step optimization of single-precision matrix multiplication (`C = A * B`, row-major, FP32) in CUDA. On a Colab T4, the final kernel is about 9-11x faster than the naive one.

**Hardware:** Google Colab, Tesla T4

**Timing method:** all stages and cuBLAS run in one program (`benchmark.cu`). Each measurement is the median of 20 launches after 5 warm-ups (`cudaEvent`). This is repeated 3 times and the middle result is reported. GFLOPS = 2n³ / time.

## Results (GFLOPS)

| Stage | Technique | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| 1 | Naive (one thread per output) | 368 | 445 | 430 |
| 2 | Shared-memory tiling | 809 | 685 | 645 |
| 3 | Register blocking (4x4 per thread) | 2858 | 2619 | 2344 |
| 4 | `float4` loads, transposed A tile, padding (64x64 tile) | 2619 | 2592 | 2444 |
| 5 | 128x128 tile, 8x8 per thread | 3891 | 4311 | 3991 |
| - | cuBLAS `cublasSgemm` | 5127 | 4203 | 3924 |

Stage 5 vs cuBLAS in this run: 75.9% (1024), 102.6% (2048), 101.7% (4096).

**Reading these numbers:** this is not a claim that Stage 5 beats cuBLAS. Timings vary on a shared Colab GPU, and other runs (with a different timing method) measured cuBLAS at 2048 well above the value here.

## What each stage changes

1. **Naive:** each thread reads its values from global memory and reuses none of them on purpose. Memory bound.
2. **Tiling:** blocks stage tiles of A and B in shared memory, so each global load is reused across the block.
3. **Register blocking:** each thread computes 4x4 outputs, so values are reused from registers.
4. **Vectorized access:** `float4` loads, A stored transposed in shared memory, and padding to reduce bank conflicts.
5. **Larger tiles:** 128x128 block tile and 8x8 outputs per thread, so each value read from shared memory is used 8 times instead of 4.

## Notes and limitations

- Stage 4 did not clearly improve on Stage 3 in this run. The two also differ in K depth (16 vs 8), so the effect of vectorization is not isolated.
- Stage 5 is furthest from cuBLAS at 1024. A likely reason is that 64 blocks do not fill the GPU evenly.
- Sizes must be multiples of 128 (no edge handling).
- Not implemented: double buffering, warp tiling, tensor cores.

## Build and run

```
nvcc -O3 -arch=native benchmark.cu -o benchmark -lcublas
./benchmark
```

Every stage is checked against cuBLAS (relative error below 1e-4) before timing.
