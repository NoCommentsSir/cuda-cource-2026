#ifndef KERNEL_H
#define KERNEL_H

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

void check(cudaError_t err);

__global__ void vecAdd(float *a, float *b, float *c, int n);
__global__ void SAXPY(float *a, float *b, float *c, int n, float k);
__global__ void ReLU(float *a, float *c, int n);
__global__ void vecAdd_ncl(float *a, float *b, float *c, int n, int stride);
__global__ void SAXPY_ncl(float *a, float *b, float *c, int n, float k, int stride);
__global__ void ReLU_ncl(float *a, float *c, int n, int stride);

#endif // KERNEL_H