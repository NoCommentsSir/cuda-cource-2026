#include "kernel.cuh"

void Check(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

__device__ unsigned char LoadPixel(const unsigned char* input, int x, int y,
                                   int width, int height) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return input[y * width + x];
}

__device__ unsigned char CalcSobelValue(int x0y0, int x1y0, int x2y0,
                                        int x0y1, int x2y1, int x0y2,
                                        int x1y2, int x2y2){
  int g_x = -x0y0 + x2y0 - 2 * x0y1 + 2 * x2y1 - x0y2 + x2y2;
  int g_y = -x0y0 - 2 *x1y0 - x2y0 + x0y2 + 2 * x1y2 + x2y2;
  float res = sqrtf(g_x * g_x + g_y * g_y);
  int value = static_cast<int>(floorf(res + 0.5f));

  if (value > 255) {
    value = 255;
  }

  return static_cast<unsigned char>(value);
}

__global__ void SobelGlobal(unsigned char *img, unsigned char *out, int width, int height) {
  
  size_t x = blockIdx.x * blockDim.x + threadIdx.x;
  size_t y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height){
    return;
  }

  if(x == 0 || x == width - 1 || y == 0 || y == height - 1){
    out[y * width + x] = 0;
    return;
  }

  out[y * width + x] = CalcSobelValue(img[(y-1) * width + (x-1)], img[(y-1) * width + x],
                                      img[(y-1) * width + (x+1)], img[y * width + (x-1)],
                                      img[y * width + (x+1)], img[(y+1) * width + (x-1)],
                                      img[(y+1) * width + x], img[(y+1) * width + (x+1)]);
}

__global__ void SobelShared(unsigned char *img, unsigned char *out, int width, int height) {

  extern __shared__ unsigned char tile[];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int sx = tx + 1;
  int sy = ty + 1;
  
  int x = blockIdx.x * blockDim.x + tx;
  int y = blockIdx.y * blockDim.y + ty;

  int tile_width = blockDim.x + 2;
  int tile_height = blockDim.y + 2;

  int global_idx = y * width + x;
  int shared_idx = (ty + 1) * tile_width + (tx + 1);

  tile[shared_idx] = LoadPixel(img, x, y, width, height);
  
  if(tx == 0){
    tile[shared_idx - 1] = LoadPixel(img, x - 1, y, width, height);
  }
  if(tx == blockDim.x - 1){
    tile[shared_idx + 1] = LoadPixel(img, x + 1, y, width, height);
  }
  if(ty == 0){
    tile[shared_idx - tile_width] = LoadPixel(img, x, y - 1, width, height);
  }
  if(ty == blockDim.y - 1){
    tile[shared_idx + tile_width] = LoadPixel(img, x, y + 1, width, height);
  }
  if(tx == 0 && ty == 0){
    tile[shared_idx - 1 - tile_width] = LoadPixel(img, x - 1, y - 1, width, height);
  }
  if(tx == blockDim.x - 1 && ty == 0){
    tile[shared_idx + 1 - tile_width] = LoadPixel(img, x + 1, y - 1, width, height);
  }
  if(tx == 0 && ty == blockDim.y - 1){
    tile[shared_idx - 1 + tile_width] = LoadPixel(img, x - 1, y + 1, width, height);
  }
  if(tx == blockDim.x - 1 && ty == blockDim.y - 1){
    tile[shared_idx + 1 + tile_width] = LoadPixel(img, x + 1, y + 1, width, height);
  }
  
  __syncthreads();

  if (x >= width || y >= height){
    return;
  }

  if(x == 0 || x == width - 1 || y == 0 || y == height - 1){
    out[global_idx] = 0;
    return;
  }

  out[global_idx] = CalcSobelValue(tile[(sy-1) * tile_width + (sx-1)], tile[(sy-1) * tile_width + sx],
                                   tile[(sy-1) * tile_width + (sx+1)], tile[sy * tile_width + (sx-1)],
                                   tile[sy * tile_width + (sx+1)], tile[(sy+1) * tile_width + (sx-1)],
                                   tile[(sy+1) * tile_width + sx], tile[(sy+1) * tile_width + (sx+1)]);
  
}

template<int BX, int BY>
__global__ void SobelSharedOptimized(unsigned char *img, unsigned char *out, int width, int height) {

  extern __shared__ unsigned char tile[];

  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  int threads = blockDim.y * blockDim.x;

  constexpr int tile_width = BX + 2;
  constexpr int tile_height = BY + 2;
  constexpr int threads = BX * BY;

  int t_x = threadIdx.x;
  int t_y = threadIdx.y;
  int sx = t_x + 1;
  int sy = t_y + 1;
  
  int g_x = blockIdx.x * blockDim.x + t_x;
  int g_y = blockIdx.y * blockDim.y + t_y;

  int global_idx = g_y * width + g_x;

  for(int i = tid; i < tile_width * tile_height; i += threads){
    int tx = i % tile_width;
    int ty = i / tile_width;
    int x = static_cast<int>(blockIdx.x * blockDim.x) + tx - 1;
    int y = static_cast<int>(blockIdx.y * blockDim.y) + ty - 1;
    tile[i] = LoadPixel(img, x, y, width, height);
  }

  __syncthreads();

  if (g_x >= width || g_y >= height) {
      return;
  }

  if(g_x == 0 || g_x == width - 1 || g_y == 0 || g_y == height - 1){
    out[global_idx] = 0;
    return;
  }

  out[global_idx] = CalcSobelValue(tile[(sy-1) * tile_width + (sx-1)], tile[(sy-1) * tile_width + sx],
                                   tile[(sy-1) * tile_width + (sx+1)], tile[sy * tile_width + (sx-1)],
                                   tile[sy * tile_width + (sx+1)], tile[(sy+1) * tile_width + (sx-1)],
                                   tile[(sy+1) * tile_width + sx], tile[(sy+1) * tile_width + (sx+1)]);
}

template __global__ void SobelSharedOptimized<32,8>(unsigned char *, unsigned char *, 
                                                    int width, int height);

