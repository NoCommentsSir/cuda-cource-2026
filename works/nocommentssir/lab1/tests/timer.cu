#include "timer.cuh"
#include <iostream>

Timer::Timer() {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
};

Timer::~Timer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
};

void Timer::start_timer() { cudaEventRecord(start); };

float Timer::stop_timer() {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float res = 0;
    cudaEventElapsedTime(&res, start, stop);
    return res;
};
