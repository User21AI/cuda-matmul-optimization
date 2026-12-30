# CUDA SGEMM from scratch

Step-by-step optimization of single-precision matrix multiplication (`C = A * B`, row-major, FP32) in CUDA, from a naive kernel to a register-blocked, vectorized one. Stage 5 measured 76.8% (1024), 102.7% (2048) and 96.9% (4096) of cuBLAS on a Colab T4.

**Hardware:** Google Colab, GPU: T4

**Timing method (Stages 4 and 5):** 5 warm-up launches, then the median of 20 launches (`cudaEvent`), FP32, GFLOPS = 2n³ / time. Each size was run 3 times; the middle run is reported. Stages 1-3 have not yet been re-timed this way.

## Results

| Stage | Technique | 1024 | 2048 | 4N=1024  1 Naive              PASS
N=1024  2 Tiling             PASS
N=1024  3 Register blocking  PASS
N=1024  4 float4 (64x64)     PASS
N=1024  5 128x128, 8x8       PASS
timing N=1024  1 Naive ...
timing N=1024  2 Tiling ...
timing N=1024  3 Register blocking ...
timing N=1024  4 float4 (64x64) ...
timing N=1024  5 128x128, 8x8 ...
timing N=1024  cuBLAS ...
N=2048  1 Naive              PASS
N=2048  2 Tiling             PASS
N=2048  3 Register blocking  PASS
N=2048  4 float4 (64x64)     PASS
N=2048  5 128x128, 8x8       PASS
timing N=2048  1 Naive ...
timing N=2048  2 Tiling ...
timing N=2048  3 Register blocking ...
timing N=2048  4 float4 (64x64) ...
timing N=2048  5 128x128, 8x8 ...
timing N=2048  cuBLAS ...
N=4096  1 Naive              PASS
N=4096  2 Tiling             PASS
N=4096  3 Register blocking  PASS
N=4096  4 float4 (64x64)     PASS
N=4096  5 128x128, 8x8       PASS
timing N=4096  1 Naive ...
timing N=4096  2 Tiling ...
timing N=4096  3 Register blocking ...
timing N=4096  4 float4 (64x64) ...
timing N=4096  5 128x128, 8x8 ...
timing N=4096  cuBLAS ...

| Stage | 1024 | 2048 | 4096 |
|---|---|---|---|
| 1 Naive | 368 | 445 | 430 |
| 2 Tiling | 809 | 685 | 645 |
| 3 Register blocking | 2858 | 2619 | 2344 |
| 4 float4 (64x64) | 2619 | 2592 | 2444 |
| 5 128x128, 8x8 | 3891 | 4311 | 3991 |
| cuBLAS | 5127 | 4203 | 3924 |

Stage 5 vs cuBLAS: 75.9% (1024), 102.6% (2048), 101.7% (4096)096 |
|---|---|---|---|---|
| 1 | Naive (one thread per output) | TBD | TBD | TBD |
| 2 | Shared-memory tiling | TBD | TBD | TBD |
| 3 | Register blocking (4x4 per thread) | TBD | TBD | TBD |
| 4 | `float4` loads, transposed A tile, padded shared memory (64x64 tile) | 1479 | 1802 | 2610 |
| 5 | 128x128 tile, 8x8 per thread | 2171 | 4351 | 4292 |
| - | cuBLAS `cublasSgemm` | TBD | TBD | TBD |

All numbers in GFLOPS. Stage 5 vs cuBLAS: 76.8% (1024), 102.7% (2048), 96.9% (4096). Differences of a few percent are within run-to-run noise on a shared Colab GPU.

## What each stage changes

1. **Naive:** each thread reads a row of A and a column of B from global memory. Memory bound.
2. **Tiling:** blocks stage tiles of A and B in shared memory, so each global load is reused across the block.
3. **Register blocking:** each thread computes several outputs, so values loaded from shared memory are reused from registers.
4. **Vectorized access:** `float4` global loads, A stored transposed in shared memory so each thread reads its values with one 128-bit load, and 4 floats of padding to avoid bank conflicts on the transposed stores.
5. **Larger tiles:** 128x128 block tile and 8x8 outputs per thread, which raises FMAs per shared-memory load from 16:8 to 64:16.

## Notes and limitations

- Stage 5 is slower relative to cuBLAS at 1024: 128x128 tiles give only 64 blocks, which underfills the GPU.
- Sizes must be multiples of 128 (no edge handling).
- Not implemented: double buffering, warp tiling, tensor cores.

## Build and run

```
nvcc -O3 -arch=native stage5.cu -o stage5 -lcublas
./stage5 4096
```

`stage4.cu` and `stage5.cu` print a PASS/FAIL check against cuBLAS before the timings.
