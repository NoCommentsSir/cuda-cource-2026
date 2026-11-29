#include "kernel.cuh"
#include "test.cuh"
#include "timer.cuh"
#include <iostream>
#include <string>

const int k_warmup_iters = 5;
const int k_measure_iters = 5;

void run_correctness_tests() {
    std::cout << "=== CORRECTNESS TESTS ===\n\n";
    std::cout << "1) Non-zeros test. \n";

    int test_sizes[5] = {255, 256, 257, 1000, 10000};
    float tol = 1e-5f;

    for (int i = 0; i < 5; i++) {
        int n = test_sizes[i];
        std::cout << "Size n = " << n << ":\n";

        float *h_a = GenerateTestData(n, 42);
        float *h_b = GenerateTestData(n, 123);
        float *h_c1 = new float[n]();
        float *h_c2 = new float[n]();
        float *h_c3 = new float[n]();

        float *cpu_c1 = new float[n]();
        float *cpu_c2 = new float[n]();
        float *cpu_c3 = new float[n]();

        VecAddCpu(h_a, h_b, cpu_c1, n);
        SaxpyCpu(h_a, h_b, cpu_c2, 2.5f, n);
        ReluCpu(h_a, cpu_c3, n);

        float *d_a, *d_b, *d_c1, *d_c2, *d_c3;
        size_t bytes = n * sizeof(float);
        Check(cudaMalloc(&d_a, bytes));
        Check(cudaMalloc(&d_b, bytes));
        Check(cudaMalloc(&d_c1, bytes));
        Check(cudaMalloc(&d_c2, bytes));
        Check(cudaMalloc(&d_c3, bytes));

        Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = 1 + (n - 1) / threads;

        VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_a, d_b, d_c2, n, 2.5f);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c2, d_c2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_a, d_c3, n);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c3, d_c3, bytes, cudaMemcpyDeviceToHost));

        Check(cudaDeviceSynchronize());

        auto res1 = CompareVectors(h_c1, cpu_c1, tol);
        auto res2 = CompareVectors(h_c2, cpu_c2, tol);
        auto res3 = CompareVectors(h_c3, cpu_c3, tol);

        std::cout << "  VecAdd: " << res1.message << "\n";
        std::cout << "  SAXPY:  " << res2.message << "\n";
        std::cout << "  ReLU:   " << res3.message << "\n\n";

        delete[] h_a;
        delete[] h_b;
        delete[] h_c1;
        delete[] h_c2;
        delete[] h_c3;
        delete[] cpu_c1;
        delete[] cpu_c2;
        delete[] cpu_c3;

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c1);
        cudaFree(d_c2);
        cudaFree(d_c3);
    }

    std::cout << "Testing with zeros (n=1000):\n";
    {
        int n = 1000;
        float tol = 1e-5f;
        float *h_a = new float[n]();
        float *h_b = new float[n]();
        float *h_c1 = new float[n]();
        float *h_c2 = new float[n]();
        float *h_c3 = new float[n]();

        float *cpu_c1 = new float[n]();
        float *cpu_c2 = new float[n]();
        float *cpu_c3 = new float[n]();

        VecAddCpu(h_a, h_b, cpu_c1, n);
        SaxpyCpu(h_a, h_b, cpu_c2, 2.5f, n);
        ReluCpu(h_a, cpu_c3, n);

        float *d_a, *d_b, *d_c1, *d_c2, *d_c3;
        size_t bytes = n * sizeof(float);
        Check(cudaMalloc(&d_a, bytes));
        Check(cudaMalloc(&d_b, bytes));
        Check(cudaMalloc(&d_c1, bytes));
        Check(cudaMalloc(&d_c2, bytes));
        Check(cudaMalloc(&d_c3, bytes));

        Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = 1 + (n - 1) / threads;

        VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_a, d_b, d_c2, n, 2.5f);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c2, d_c2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_a, d_c3, n);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c3, d_c3, bytes, cudaMemcpyDeviceToHost));

        Check(cudaDeviceSynchronize());

        auto res1 = CompareVectors(h_c1, cpu_c1, tol);
        auto res2 = CompareVectors(h_c2, cpu_c2, tol);
        auto res3 = CompareVectors(h_c3, cpu_c3, tol);

        std::cout << "  VecAdd: " << res1.message << "\n";
        std::cout << "  SAXPY:  " << res2.message << "\n";
        std::cout << "  ReLU:   " << res3.message << "\n\n";

        delete[] h_a;
        delete[] h_b;
        delete[] h_c1;
        delete[] h_c2;
        delete[] h_c3;
        delete[] cpu_c1;
        delete[] cpu_c2;
        delete[] cpu_c3;

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c1);
        cudaFree(d_c2);
        cudaFree(d_c3);
    }

    std::cout << "Testing with mixed signs (n=1000):\n";
    {
        int n = 1000;
        float *h_a = GenerateMixedSigns(1000);
        float *h_b = GenerateMixedSigns(1000);
        float *h_c1 = new float[n]();
        float *h_c2 = new float[n]();
        float *h_c3 = new float[n]();

        float *cpu_c1 = new float[n]();
        float *cpu_c2 = new float[n]();
        float *cpu_c3 = new float[n]();

        VecAddCpu(h_a, h_b, cpu_c1, n);
        SaxpyCpu(h_a, h_b, cpu_c2, 2.5f, n);
        ReluCpu(h_a, cpu_c3, n);

        float *d_a, *d_b, *d_c1, *d_c2, *d_c3;
        size_t bytes = n * sizeof(float);
        Check(cudaMalloc(&d_a, bytes));
        Check(cudaMalloc(&d_b, bytes));
        Check(cudaMalloc(&d_c1, bytes));
        Check(cudaMalloc(&d_c2, bytes));
        Check(cudaMalloc(&d_c3, bytes));

        Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = 1 + (n - 1) / threads;

        VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_a, d_b, d_c2, n, 2.5f);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c2, d_c2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_a, d_c3, n);
        Check(cudaGetLastError());
        Check(cudaMemcpy(h_c3, d_c3, bytes, cudaMemcpyDeviceToHost));

        Check(cudaDeviceSynchronize());

        auto res1 = CompareVectors(h_c1, cpu_c1, tol);
        auto res2 = CompareVectors(h_c2, cpu_c2, tol);
        auto res3 = CompareVectors(h_c3, cpu_c3, tol);

        std::cout << "  VecAdd: " << res1.message << "\n";
        std::cout << "  SAXPY:  " << res2.message << "\n";
        std::cout << "  ReLU:   " << res3.message << "\n\n";

        delete[] h_a;
        delete[] h_b;
        delete[] h_c1;
        delete[] h_c2;
        delete[] h_c3;
        delete[] cpu_c1;
        delete[] cpu_c2;
        delete[] cpu_c3;

        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c1);
        cudaFree(d_c2);
        cudaFree(d_c3);
    }
}

void run_performance_tests() {
    std::cout << "\n=== PERFORMANCE TESTS ===\n\n";

    int sizes[8] = {1000, 10000, 100000, 500000, 1000000, 5000000, 10000000, 20000000};
    int block_sizes[6] = {32, 64, 128, 256, 512, 1024};
    int stride = 8;

    for (int i = 0; i < 8; i++) {
        int n = sizes[i];
        std::cout << "Size: " << n << "\n";

        float *h_a = GenerateTestData(n, 42);
        float *h_b = GenerateTestData(n, 123);
        float *h_c1 = new float[n]();
        float *h_C1_ncl = new float[n]();

        float *d_a, *d_b, *d_c1, *d_C1_ncl;
        size_t bytes = n * sizeof(float);
        Check(cudaMalloc(&d_a, bytes));
        Check(cudaMalloc(&d_b, bytes));
        Check(cudaMalloc(&d_c1, bytes));
        Check(cudaMalloc(&d_C1_ncl, bytes));

        Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

        for (int j = 0; j < 6; j++) {
            int threads = block_sizes[j];
            int blocks = 1 + (n - 1) / threads;
            // 1. Прогрев
            for (int w = 0; w < k_warmup_iters; ++w) {
                VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
                Check(cudaGetLastError());
                Check(cudaDeviceSynchronize());
                VecAddNcl<<<blocks, threads>>>(d_a, d_b, d_c1, n, stride);
                Check(cudaGetLastError());
                Check(cudaDeviceSynchronize());
            }

            // 2. Замеры
            double avg_h2d = 0, avg_d2h = 0;
            double avg_kernel = 0, avg_kernel_ncl = 0;
            double avg_total = 0, avg_total_ncl = 0;

            for (int m = 0; m < k_measure_iters; ++m) {
                Timer timer;

                // Замер H2D
                timer.StartTimer();
                Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
                Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
                Check(cudaDeviceSynchronize());
                avg_h2d += timer.StopTimer();

                // Замер Ядра
                timer.StartTimer();
                VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
                Check(cudaGetLastError());
                Check(cudaDeviceSynchronize());
                avg_kernel += timer.StopTimer();

                // Замер Ядра (некоалесцированный)
                timer.StartTimer();
                VecAddNcl<<<blocks, threads>>>(d_a, d_b, d_C1_ncl, n, stride);
                Check(cudaGetLastError());
                Check(cudaDeviceSynchronize());
                avg_kernel_ncl += timer.StopTimer();

                // Замер D2H
                timer.StartTimer();
                Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));
                Check(cudaDeviceSynchronize());
                avg_d2h += timer.StopTimer();

                // Замер общего времени
                timer.StartTimer();
                Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
                Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
                VecAdd<<<blocks, threads>>>(d_a, d_b, d_c1, n);
                Check(cudaGetLastError());
                Check(cudaMemcpy(h_c1, d_c1, bytes, cudaMemcpyDeviceToHost));
                Check(cudaDeviceSynchronize());
                avg_total += timer.StopTimer();

                // Замер общего времени (некоалесцированный)
                timer.StartTimer();
                Check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
                Check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
                VecAddNcl<<<blocks, threads>>>(d_a, d_b, d_C1_ncl, n, stride);
                Check(cudaGetLastError());
                Check(cudaMemcpy(h_C1_ncl, d_C1_ncl, bytes, cudaMemcpyDeviceToHost));
                Check(cudaDeviceSynchronize());
                avg_total_ncl += timer.StopTimer();
            }

            std::cout << "  Block size " << threads << ": "
                      << "H2D = " << (avg_h2d / k_measure_iters) << "ms, "
                      << "Kernel (cl) = " << (avg_kernel / k_measure_iters) << "ms, "
                      << "Kernel (ncl) = " << (avg_kernel_ncl / k_measure_iters) << "ms, "
                      << "D2H = " << (avg_d2h / k_measure_iters) << "ms, "
                      << "Total(avg cl) = " << (avg_total / k_measure_iters) << "ms, "
                      << "Total(avg ncl) = " << (avg_total_ncl / k_measure_iters) << "ms\n";
        }

        delete[] h_a;
        delete[] h_b;
        delete[] h_c1;
        delete[] h_C1_ncl;
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c1);
        cudaFree(d_C1_ncl);
        std::cout << "\n";
    }
}

int main() {
    run_correctness_tests();
    run_performance_tests();
    return 0;
}