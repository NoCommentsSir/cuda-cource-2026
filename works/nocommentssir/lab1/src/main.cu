#include "kernel.cuh"
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <string>

enum ExitCode { EXIT_OK = 0, EXIT_RUNTIME_ERR = 1, EXIT_BAD_ARGS = 2 };

struct Config {
    std::string inputPath;
    std::string outputPath;
    std::string workMode = "coalesced";
    int stride = 2;
};

bool getData(std::string path, int &n, float &k, float *&h_A, float *&h_B) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "Error: cannot open input file '" << path << "'\n";
        return false;
    }

    if (in.is_open()) {
        in >> n >> k;
        int i = 0;
        h_A = new float[n];
        h_B = new float[n];
        while (i < n) {
            in >> h_A[i] >> h_B[i];
            i++;
        }
    }
    in.close();
    return true;
}

bool saveData(std::string path, float *&h_C1, float *&h_C2, float *&h_C3, int &n) {
    std::ofstream out(path);
    if (!out.is_open()) {
        std::cerr << "Error: cannot open output file '" << path << "' for writing\n";
        return false;
    }

    if (out.is_open()) {
        for (int i = 0; i < n; i++) {
            out << h_C1[i] << " " << h_C2[i] << " " << h_C3[i] << std::endl;
            if (!out.good()) {
                std::cerr << "Error: write failed for '" << path << "'\n";
                return false;
            }
        }
    }
    out.close();
    return true;
}

Config parseCommandLine(int argc, char *argv[]) {
    Config config;

    static struct option long_options[] = {{"input", required_argument, 0, 'i'},
                                           {"output", required_argument, 0, 'o'},
                                           {"mode", optional_argument, 0, 'm'},
                                           {"help", no_argument, 0, 'h'},
                                           {0, 0, 0, 0}};

    int opt;
    while ((opt = getopt_long(argc, argv, "i:o:m:s:h", long_options, nullptr)) != -1) {
        switch (opt) {
        case 'i':
            config.inputPath = optarg;
            break;
        case 'o':
            config.outputPath = optarg;
            break;
        case 'm':
            config.workMode = optarg;
            break;
        case 's':
            config.stride = std::atoi(optarg);
            break;
        case 'h':
            std::cout << "Usage: " << argv[0]
                      << " --input <file> --output <file> [--mode <coalesced|non-coalesced>] "
                         "[--stride <N>]\n";
            std::cout << "       " << argv[0] << " -i <file> -o <file> [-m <mode>] [-s <stride>]\n";
            exit(EXIT_OK);
        default:
            std::cerr << "Try '" << argv[0] << " --help' for more information.\n";
            exit(EXIT_BAD_ARGS);
        }
    }

    if (config.inputPath.empty() || config.outputPath.empty()) {
        std::cerr << "Error: both --input and --output are required\n";
        std::cerr << "Usage: " << argv[0] << " --input <file> --output <file>\n";
        exit(EXIT_BAD_ARGS);
    }

    if (config.workMode != "coalesced" && config.workMode != "non-coalesced") {
        std::cerr << "Error: mode must be 'coalesced' or 'non-coalesced'\n";
        std::exit(EXIT_BAD_ARGS);
    }

    if (config.stride < 1) {
        std::cerr << "Error: stride must be >= 1\n";
        std::exit(EXIT_BAD_ARGS);
    }

    return config;
}

int main(int argc, char *argv[]) {
    Config config = parseCommandLine(argc, argv);

    int n = 0;
    float k = 0.0f;
    float *h_A = nullptr;
    float *h_B = nullptr;

    getData(config.inputPath, n, k, h_A, h_B);
    if (!getData(config.inputPath, n, k, h_A, h_B)) {
        return EXIT_BAD_ARGS;
    }

    size_t bytes = n * sizeof(float);
    float *h_C1 = new float[n]();
    float *h_C2 = new float[n]();
    float *h_C3 = new float[n]();

    float *d_A, *d_B, *d_C1, *d_C2, *d_C3;
    check(cudaMalloc(&d_A, bytes));
    check(cudaMalloc(&d_B, bytes));
    check(cudaMalloc(&d_C1, bytes));
    check(cudaMalloc(&d_C2, bytes));
    check(cudaMalloc(&d_C3, bytes));

    check(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = 1 + (n - 1) / threads;

    if (config.workMode == "coalesced") {
        // Коалесцированный режим
        vecAdd<<<blocks, threads>>>(d_A, d_B, d_C1, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));

        SAXPY<<<blocks, threads>>>(d_A, d_B, d_C2, n, k);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C2, d_C2, bytes, cudaMemcpyDeviceToHost));

        ReLU<<<blocks, threads>>>(d_A, d_C3, n);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C3, d_C3, bytes, cudaMemcpyDeviceToHost));
    } else {
        // Некоалесцированный режим
        vecAdd_ncl<<<blocks, threads>>>(d_A, d_B, d_C1, n, config.stride);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C1, d_C1, bytes, cudaMemcpyDeviceToHost));

        SAXPY_ncl<<<blocks, threads>>>(d_A, d_B, d_C2, n, k, config.stride);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C2, d_C2, bytes, cudaMemcpyDeviceToHost));

        ReLU_ncl<<<blocks, threads>>>(d_A, d_C3, n, config.stride);
        check(cudaGetLastError());
        check(cudaMemcpy(h_C3, d_C3, bytes, cudaMemcpyDeviceToHost));
    }

    check(cudaDeviceSynchronize());

    saveData(config.outputPath, h_C1, h_C2, h_C3, n);

    delete[] h_A;
    delete[] h_B;
    delete[] h_C1;
    delete[] h_C2;
    delete[] h_C3;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C1);
    cudaFree(d_C2);
    cudaFree(d_C3);

    return EXIT_OK;
}