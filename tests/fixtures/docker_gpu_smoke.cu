#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define CUDA_OK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; \
} } while (0)

__global__ void add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 20;
    const size_t bytes = n * sizeof(float);
    int devices;
    CUDA_OK(cudaGetDeviceCount(&devices));
    if (devices != 1) return 2;
    cudaDeviceProp p;
    CUDA_OK(cudaGetDeviceProperties(&p, 0));
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) { a[i] = i % 1024; b[i] = i % 64; }
    float *da, *db, *dc;
    CUDA_OK(cudaMalloc(&da, bytes));
    CUDA_OK(cudaMalloc(&db, bytes));
    CUDA_OK(cudaMalloc(&dc, bytes));
    CUDA_OK(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) if (c[i] != a[i] + b[i]) return 3;
    CUDA_OK(cudaFree(da)); CUDA_OK(cudaFree(db)); CUDA_OK(cudaFree(dc));
    std::printf("GPU_SMOKE_PASS device=%s elements=%d\n", p.name, n);
    return 0;
}
