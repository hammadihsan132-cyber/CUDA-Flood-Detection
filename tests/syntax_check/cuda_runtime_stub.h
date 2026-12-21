// SYNTAX-CHECK STUB ONLY (declares just enough of the CUDA runtime for clang's CUDA frontend).
#pragma once
#include <stddef.h>
#include <math.h>
#define __constant__ __attribute__((constant))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#include <__clang_cuda_builtin_vars.h>
struct dim3 { unsigned x,y,z; __host__ __device__ dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
extern "C" unsigned __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0, void *stream = 0);
extern "C" int __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim, size_t *sharedMem, void *stream);
extern "C" int cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, void*);
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
struct cudaDeviceProp { char name[256]; int major, minor; size_t totalGlobalMem; int multiProcessorCount, maxThreadsPerBlock, maxThreadsPerMultiProcessor, warpSize; size_t sharedMemPerBlock; };
struct CUevent_st; typedef CUevent_st* cudaEvent_t;
const char* cudaGetErrorString(cudaError_t); cudaError_t cudaGetLastError();
cudaError_t cudaDeviceSynchronize(); cudaError_t cudaGetDeviceCount(int*); cudaError_t cudaSetDevice(int); cudaError_t cudaGetDevice(int*);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int); cudaError_t cudaRuntimeGetVersion(int*); cudaError_t cudaDriverGetVersion(int*);
cudaError_t cudaMemGetInfo(size_t*, size_t*); cudaError_t cudaMalloc(void**, size_t); cudaError_t cudaFree(void*);
cudaError_t cudaMallocHost(void**, size_t); cudaError_t cudaFreeHost(void*);
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t cudaMemcpy2D(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind);
cudaError_t cudaEventCreate(cudaEvent_t*); cudaError_t cudaEventDestroy(cudaEvent_t); cudaError_t cudaEventRecord(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t); cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);
template <class T> cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int*, T, int, size_t);
__device__ float fmaxf(float, float); __device__ float fminf(float, float); __device__ float fmodf(float, float);
extern "C" int cudaConfigureCall(dim3, dim3, size_t = 0, void* = 0); extern "C" int cudaSetupArgument(const void*, size_t, size_t); extern "C" int cudaLaunch(const void*);
