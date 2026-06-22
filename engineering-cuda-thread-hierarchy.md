# CUDA Thread Hierarchy (Grid, Block, Threads)

**Source:** [https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-hierarchy](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-hierarchy)  
**Topic:** `cuda`  
**Tags:** `cuda`, `nvidia`

## 1. Problem

- CUDA kernels need a portable way to map many GPU threads onto 1D, 2D, or 3D problem domains such as vectors, matrices, and volumes.
- A single block is limited by per-SM resources, so large inputs must be split across many independently scheduled blocks.

## 2. Solution

- CUDA exposes **threadIdx** as a three-component vector inside each **thread block**, letting kernels address elements with 1D, 2D, or 3D coordinates.
- The launch configuration syntax **<<<...>>>** accepts `int` or **dim3** values for blocks per **grid** and threads per block, so host code sizes the execution layout to the data.
- Within a kernel, **blockIdx**, **blockDim**, and **threadIdx** combine into global indices, while boundary checks cover non-divisible problem sizes (see [**3a**](#3a) and [**4a**](#4a)).
- Blocks must be independent so CUDA can schedule them in any order across cores; cooperation is scoped within a block via **shared memory** and **__syncthreads()**.

## 3. Key concepts

- **threadIdx** - built-in 3D thread coordinate within a block; for a 2D block of size `(Dx, Dy)`, a local linear ID is `x + y * Dx`.
- **thread block** - a 1D, 2D, or 3D group of threads that runs on one streaming multiprocessor and is limited to 1024 threads on current GPUs.
- **grid** - a 1D, 2D, or 3D collection of equally shaped blocks; **blockIdx** identifies the block and **blockDim** reports the block dimensions inside the kernel.
- **dim3** - convenience type used in **<<<...>>>** launches to describe multidimensional block and **grid** sizes.
- **Thread Block Cluster** - optional compute capability 9.0 hierarchy level that co-schedules blocks on one GPU Processing Cluster and can be launched with attributes such as `__cluster_dims__` or **cudaLaunchKernelEx**.

## 4. Code examples

<a id="3a"></a>

**3a** Launch a 2D matrix-add kernel across a grid of blocks:

```cpp
__global__ void MatAdd(const float* A, const float* B, float* C, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        int idx = row * N + col;
        C[idx] = A[idx] + B[idx];
    }
}

void launchMatAdd(const float* d_A, const float* d_B, float* d_C, int N) {
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(
        (N + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (N + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    MatAdd<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
}
```


## 5. Visualisation

<a id="4a"></a>

### 4a — CUDA grid-to-thread hierarchy and 2D global index calculation

![4a](assets/engineering-cuda-thread-hierarchy-4a.png)
