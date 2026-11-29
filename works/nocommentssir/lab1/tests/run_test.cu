#include "kernel.cuh"
#include "test.cuh"
#include "timer.cuh"
#include <iostream>
#include <string>

const int WARMUP_ITERS = 5;
const int MEASURE_ITERS = 5;

void run_correctness_tests() {
    std::cout << "=== CORRECTNESS TESTS ===\n\n";
    std::cout << "1) Non-zeros test. \n";

    int test_sizes[5] = {255, 256, 257, 1000, 10000};
    float tol = 1e-5f;

    for (int i = 0; i < 5; i++) {
        int n = test_sizes[i];
        std::cout << "Size n = " << n << ":\n";

        float *h_A = generate_test_data(n, 42);
        float *h_B = generate_test_data(n, 123);
        float *h_C1 = new float[n]();
        float *h_C2 = new float[n]();
        float *h_C3 = new float[n]();

        float *cpu_C1 = new float[n]();
        float *cpu_C2 = new float[n]();
        float *cpu_C3 = new float[n]();

        vecAdd_cpu(h_A, h_B, cpu_C1, n);
        SAXPY_cpu(h_A, h_B, cpu_C2, 2.5f, n);
        ReLU_cpu(h_A, cpu_C3, n);

        float *d_A, *d_B, *d_C1, *d_C2, *d_C3;
        size_t bytes = n * sizeof(float);
        check(cudaMalloc(&d_A, bytes));
        check(cudaMalloc(&d_B, bytes));
        check(cudaMalloc(&d_C1, bytes));
        check(cudaMalloc(&d_C2, bytes));
        check(cudaMalloc(&d_C3, bytes));

        check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = 1 + (n - 1) / threads;

        vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_A, d_B, d_C2, n, 2.5f);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C2, d_C2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_A, d_C3, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C3, d_C3, bytes, cudaMemcpyDeviceToHost));

        check(cudaDeviceSynchronize());

        auto res1 = compare_vectors(h_C1, cpu_C1, tol);
        auto res2 = compare_vectors(h_C2, cpu_C2, tol);
        auto res3 = compare_vectors(h_C3, cpu_C3, tol);

        std::cout << "  vecAdd: " << res1.message << "\n";
        std::cout << "  SAXPY:  " << res2.message << "\n";
        std::cout << "  ReLU:   " << res3.message << "\n\n";

        delete[] h_A;
        delete[] h_B;
        delete[] h_C1;
        delete[] h_C2;
        delete[] h_C3;
        delete[] cpu_C1;
        delete[] cpu_C2;
        delete[] cpu_C3;

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C1);
        cudaFree(d_C2);
        cudaFree(d_C3);
    }

    std::cout << "Testing with zeros (n=1000):\n";
    {
        int n = 1000;
        float tol = 1e-5f;
        float *h_A = new float[n]();
        float *h_B = new float[n]();
        float *h_C1 = new float[n]();
        float *h_C2 = new float[n]();
        float *h_C3 = new float[n]();

        float *cpu_C1 = new float[n]();
        float *cpu_C2 = new float[n]();
        float *cpu_C3 = new float[n]();

        vecAdd_cpu(h_A, h_B, cpu_C1, n);
        SAXPY_cpu(h_A, h_B, cpu_C2, 2.5f, n);
        ReLU_cpu(h_A, cpu_C3, n);

        float *d_A, *d_B, *d_C1, *d_C2, *d_C3;
        size_t bytes = n * sizeof(float);
        check(cudaMalloc(&d_A, bytes));
        check(cudaMalloc(&d_B, bytes));
        check(cudaMalloc(&d_C1, bytes));
        check(cudaMalloc(&d_C2, bytes));
        check(cudaMalloc(&d_C3, bytes));

        check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = 1 + (n - 1) / threads;

        vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_A, d_B, d_C2, n, 2.5f);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C2, d_C2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_A, d_C3, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C3, d_C3, bytes, cudaMemcpyDeviceToHost));

        check(cudaDeviceSynchronize());

        auto res1 = compare_vectors(h_C1, cpu_C1, tol);
        auto res2 = compare_vectors(h_C2, cpu_C2, tol);
        auto res3 = compare_vectors(h_C3, cpu_C3, tol);

        std::cout << "  vecAdd: " << res1.message << "\n";
        std::cout << "  SAXPY:  " << res2.message << "\n";
        std::cout << "  ReLU:   " << res3.message << "\n\n";

        delete[] h_A;
        delete[] h_B;
        delete[] h_C1;
        delete[] h_C2;
        delete[] h_C3;
        delete[] cpu_C1;
        delete[] cpu_C2;
        delete[] cpu_C3;

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C1);
        cudaFree(d_C2);
        cudaFree(d_C3);
    }

    std::cout << "Testing with mixed signs (n=1000):\n";
    {
        int n = 1000;
        float *h_A = generate_mixed_signs(1000);
        float *h_B = generate_mixed_signs(1000);
        float *h_C1 = new float[n]();
        float *h_C2 = new float[n]();
        float *h_C3 = new float[n]();

        float *cpu_C1 = new float[n]();
        float *cpu_C2 = new float[n]();
        float *cpu_C3 = new float[n]();

        vecAdd_cpu(h_A, h_B, cpu_C1, n);
        SAXPY_cpu(h_A, h_B, cpu_C2, 2.5f, n);
        ReLU_cpu(h_A, cpu_C3, n);

        float *d_A, *d_B, *d_C1, *d_C2, *d_C3;
        size_t bytes = n * sizeof(float);
        check(cudaMalloc(&d_A, bytes));
        check(cudaMalloc(&d_B, bytes));
        check(cudaMalloc(&d_C1, bytes));
        check(cudaMalloc(&d_C2, bytes));
        check(cudaMalloc(&d_C3, bytes));

        check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        int threads = 256;
        int blocks = 1 + (n - 1) / threads;

        vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_A, d_B, d_C2, n, 2.5f);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C2, d_C2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_A, d_C3, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C3, d_C3, bytes, cudaMemcpyDeviceToHost));

        check(cudaDeviceSynchronize());

        auto res1 = compare_vectors(h_C1, cpu_C1, tol);
        auto res2 = compare_vectors(h_C2, cpu_C2, tol);
        auto res3 = compare_vectors(h_C3, cpu_C3, tol);

        std::cout << "  vecAdd: " << res1.message << "\n";
        std::cout << "  SAXPY:  " << res2.message << "\n";
        std::cout << "  ReLU:   " << res3.message << "\n\n";

        delete[] h_A;
        delete[] h_B;
        delete[] h_C1;
        delete[] h_C2;
        delete[] h_C3;
        delete[] cpu_C1;
        delete[] cpu_C2;
        delete[] cpu_C3;

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C1);
        cudaFree(d_C2);
        cudaFree(d_C3);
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

        float *h_A = generate_test_data(n, 42);
        float *h_B = generate_test_data(n, 123);
        float *h_C1 = new float[n]();
        float *h_C1_ncl = new float[n]();

        float *d_A, *d_B, *d_C1, *d_C1_ncl;
        size_t bytes = n * sizeof(float);
        check(cudaMalloc(&d_A, bytes));
        check(cudaMalloc(&d_B, bytes));
        check(cudaMalloc(&d_C1, bytes));
        check(cudaMalloc(&d_C1_ncl, bytes));

        check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        for (int j = 0; j < 6; j++) {
            int threads = block_sizes[j];
            int blocks = 1 + (n - 1) / threads;
            // 1. Прогрев
            for (int w = 0; w < WARMUP_ITERS; ++w) {
                vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
                vecAdd_ncl<<<blocks, threads>>>(d_A, d_B, d_C1, n, stride);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
            }

            // 2. Замеры
            double avg_h2d = 0, avg_d2h = 0;
            double avg_kernel = 0, avg_kernel_ncl = 0;
            double avg_total = 0, avg_total_ncl = 0;

            for (int m = 0; m < MEASURE_ITERS; ++m) {
                Timer timer;

                // Замер H2D
                timer.start_timer();
                check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
                check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
                check(cudaDeviceSynchronize());
                avg_h2d += timer.stop_timer();

                // Замер Ядра
                timer.start_timer();
                vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
                avg_kernel += timer.stop_timer();

                // Замер Ядра (некоалесцированный)
                timer.start_timer();
                vecAdd_ncl<<<blocks, threads>>>(d_A, d_B, d_C1_ncl, n, stride);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
                avg_kernel_ncl += timer.stop_timer();

                // Замер D2H
                timer.start_timer();
                check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));
                check(cudaDeviceSynchronize());
                avg_d2h += timer.stop_timer();

                // Замер общего времени
                timer.start_timer();
                check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
                check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
                vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
                check(cudaGetLastError());
                check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));
                check(cudaDeviceSynchronize());
                avg_total += timer.stop_timer();

                // Замер общего времени (некоалесцированный)
                timer.start_timer();
                check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
                check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));
                vecAdd_ncl<<<blocks, threads>>>(d_A, d_B, d_C1_ncl, n, stride);
                check(cudaGetLastError());
                check(cudaMemcpy(h_C1_ncl, d_C1_ncl, bytes, cudaMemcpyDeviceToHost));
                check(cudaDeviceSynchronize());
                avg_total_ncl += timer.stop_timer();
            }

            std::cout << "  Block size " << threads << ": "
                      << "H2D = " << (avg_h2d / MEASURE_ITERS) << "ms, "
                      << "Kernel (cl) = " << (avg_kernel / MEASURE_ITERS) << "ms, "
                      << "Kernel (ncl) = " << (avg_kernel_ncl / MEASURE_ITERS) << "ms, "
                      << "D2H = " << (avg_d2h / MEASURE_ITERS) << "ms, "
                      << "Total(avg cl) = " << (avg_total / MEASURE_ITERS) << "ms, "
                      << "Total(avg ncl) = " << (avg_total_ncl / MEASURE_ITERS) << "ms\n";
        }

        delete[] h_A;
        delete[] h_B;
        delete[] h_C1;
        delete[] h_C1_ncl;
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C1);
        cudaFree(d_C1_ncl);
        std::cout << "\n";
    }
}

int main() {
    run_correctness_tests();
    run_performance_tests();
    return 0;
}