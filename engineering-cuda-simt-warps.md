# SIMT Architecture and Warps

**Source:** [https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#simt-architecture](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#simt-architecture)  
**Topic:** `cuda`  
**Tags:** `cuda`

## 1. Problem

- CUDA kernels expose many scalar threads, but NVIDIA Streaming Multiprocessors execute and schedule them in fixed groups called warps.
- Branch divergence inside a **warp** reduces efficiency because the **warp** executes each taken path with non-participating threads disabled.
- Code that assumes implicit **warp**-synchronous execution can be incorrect on NVIDIA Volta and later, where **Independent Thread Scheduling** changes which lanes participate.

## 2. Solution

- Treat a **warp** as 32 consecutive thread IDs from a **thread block** that are created, managed, scheduled, and executed together by the multiprocessor.
- Write kernels as independent scalar-thread code for correctness, then structure hot paths so threads in the same **warp** seldom diverge.
- Use explicit **warp**-level synchronization and masks, such as `__syncwarp()` and `*_sync` intrinsics, when lanes exchange data or participate in collectives (3a, 3b).
- Remember that different warps execute independently even when their branch paths differ; the divergence penalty is a within-**warp** effect (see [**4a**](#4a)).

## 3. Key concepts

- **SIMT** — Single-Instruction, Multiple-Thread execution lets CUDA programmers write scalar thread code while the hardware groups active lanes for high-throughput instruction issue.
- **Warp** — a group of 32 parallel threads with consecutive increasing thread IDs; the first **warp** in a block contains thread 0.
- **Active threads** — lanes participating in the current instruction; lanes can be inactive because they exited, took another branch path, or lie beyond the block size.
- **Independent Thread Scheduling** — on Volta and later, the GPU keeps per-thread execution state and can diverge or reconverge at sub-**warp** granularity.
- **Warp-synchronous code** — code that implicitly assumes same-**warp** threads are synchronized at every instruction; NVIDIA recommends revisiting it for Volta and beyond.

## 4. Code examples

<a id="3a"></a>

**3a** Use an explicit mask for a warp vote:

```cpp
__global__ void threshold_pack(const float* data, unsigned* out, int n, float threshold) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x % warpSize;
  int warp = tid / warpSize;

  unsigned active = __ballot_sync(0xffffffffu, tid < n);
  unsigned bits = __ballot_sync(active, tid < n && data[tid] > threshold);

  if (lane == 0) out[warp] = bits;
}
```

<a id="3b"></a>

**3b** Synchronize before same-warp shared-memory exchange:

```cpp
__global__ void neighbor_sum(const float* in, float* out) {
  __shared__ float tile[256];
  int tid = threadIdx.x;
  int gid = blockIdx.x * blockDim.x + tid;

  tile[tid] = in[gid];
  __syncwarp();

  out[gid] = tile[tid] + tile[tid ^ 1];
}
```


## 5. Visualisation

<a id="4a"></a>

### 4a — How an SM partitions a block into warps and handles divergence

![4a](assets/engineering-cuda-simt-warps-4a.png)
