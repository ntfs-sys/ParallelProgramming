// Лабораторная работа №4: перемножение квадратных матриц на CUDA.
//
// Одна нить считает один элемент C[row][col]. Исследуются размеры матриц и конфигурации блоков
// (block.x — по столбцам, block.y — по строкам). Время ядра меряется cudaEvent'ами, усредняется
// по нескольким запускам после прогревочного. Результаты всех конфигураций сравниваются между
// собой, результат первой конфигурации пишется в файл для проверки numpy (py/main.py).
//
// Запуск: ./lab4_cuda [--data DIR] [--out DIR] [--reps 5] [--csv файл]
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err_ = (call);                                                            \
        if (err_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
                         __LINE__);                                                           \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace fs = std::filesystem;

__global__ void matMulKernel(const int* A, const int* B, long long* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        long long sum = 0;
        for (int k = 0; k < N; ++k) sum += static_cast<long long>(A[row * N + k]) * B[k * N + col];
        C[row * N + col] = sum;
    }
}

static bool loadVector(std::vector<int>& vec, const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return false;
    int number;
    while (file >> number) vec.push_back(number);
    return true;
}

static void saveVector(const std::vector<int>& vec, const std::string& path) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Error open file: " + path);
    for (int x : vec) file << x << '\n';
}

static std::vector<int> generateRandomMatrix(std::size_t count, unsigned seed, int lo = 0, int hi = 100) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int> m(count);
    for (auto& x : m) x = dist(gen);
    return m;
}

// Тот же формат, что в lab1: строки с '#' пропускает numpy (comments='#')
static void saveResult(const std::vector<long long>& result, const std::string& path, std::size_t size,
                       double elapsed_ms) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Error open file: " + path);

    file << "#Execution time: " << elapsed_ms << " ms\n";
    file << "#Number of matrix elements: " << size * size << "\n\n";
    for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size; ++j) file << std::setw(12) << result[i * size + j];
        file << '\n';
    }
}

int main(int argc, char** argv) {
    std::string dataDir = "../../../lab4/data", outDir, csvPath;
    int reps = 5;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--data") && i + 1 < argc) dataDir = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) outDir = argv[++i];
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csvPath = argv[++i];
    }
    if (outDir.empty()) outDir = dataDir + "/result";

    constexpr std::array<int, 6> sizes = {200, 400, 800, 1200, 1600, 2000};
    // {block.x, block.y}: квадратные и вытянутые блоки (макс. 1024 нити в блоке)
    const std::vector<std::pair<int, int>> block_configs = {{8, 8}, {16, 16}, {32, 32}, {32, 8}, {8, 32}};

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << ", reps = " << reps << "\n\n";
    std::cout << std::left << std::setw(8) << "Size" << " | " << std::setw(7) << "BlockX" << " | "
              << std::setw(7) << "BlockY" << " | " << std::setw(12) << "Grid" << " | " << std::setw(12)
              << "Time (ms)" << " | match\n";
    std::cout << "---------+---------+---------+--------------+--------------+------\n";

    auto dataPath = [&](int n, int idx) {
        return dataDir + "/m" + std::to_string(n) + "_" + std::to_string(idx) + ".txt";
    };

    for (int size : sizes) {
        const std::size_t nn = static_cast<std::size_t>(size) * size;
        std::vector<int> h_A, h_B;
        bool loaded = loadVector(h_A, dataPath(size, 1)) && loadVector(h_B, dataPath(size, 2));
        if (loaded && (h_A.size() != nn || h_B.size() != nn)) {
            std::fprintf(stderr, "Wrong element count in data files for N=%d\n", size);
            return 1;
        }
        if (!loaded) {
            h_A = generateRandomMatrix(nn, 1000u + static_cast<unsigned>(size));
            h_B = generateRandomMatrix(nn, 2000u + static_cast<unsigned>(size));
            saveVector(h_A, dataPath(size, 1));
            saveVector(h_B, dataPath(size, 2));
        }

        int *d_A = nullptr, *d_B = nullptr;
        long long* d_C = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, nn * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_B, nn * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_C, nn * sizeof(long long)));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), nn * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), nn * sizeof(int), cudaMemcpyHostToDevice));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        std::vector<long long> reference(nn), h_C(nn);
        bool haveReference = false;
        double referenceMs = 0.0;

        for (auto [bx, by] : block_configs) {
            dim3 block(bx, by);
            dim3 grid((size + block.x - 1) / block.x, (size + block.y - 1) / block.y);

            // Прогрев: инициализация контекста и первый запуск ядра не должны попасть в замер
            matMulKernel<<<grid, block>>>(d_A, d_B, d_C, size);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemset(d_C, 0, nn * sizeof(long long)));  // чтобы не принять старый результат за новый

            double totalMs = 0.0;
            for (int r = 0; r < reps; ++r) {
                CUDA_CHECK(cudaEventRecord(ev0));
                matMulKernel<<<grid, block>>>(d_A, d_B, d_C, size);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaGetLastError());
                float ms = 0.f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                totalMs += ms;
            }
            double avgMs = totalMs / reps;

            CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, nn * sizeof(long long), cudaMemcpyDeviceToHost));
            bool match = true;
            if (!haveReference) {
                reference = h_C;
                referenceMs = avgMs;
                haveReference = true;
            } else {
                match = (h_C == reference);
            }

            std::cout << std::left << std::setw(8) << size << " | " << std::setw(7) << bx << " | " << std::setw(7)
                      << by << " | " << std::setw(12) << (std::to_string(grid.x) + "x" + std::to_string(grid.y))
                      << " | " << std::setw(12) << std::fixed << std::setprecision(3) << avgMs << " | "
                      << (match ? "ok" : "MISMATCH") << '\n';

            if (!csvPath.empty()) {
                bool fresh = !fs::exists(csvPath);
                std::ofstream csv(csvPath, std::ios::app);
                if (fresh) csv << "N,block_x,block_y,time_ms\n";
                csv << size << ',' << bx << ',' << by << ',' << avgMs << '\n';
            }
        }

        // Результат первой конфигурации (все остальные с ним сверены) — для проверки numpy
        saveResult(reference, outDir + "/result" + std::to_string(size) + ".txt", static_cast<std::size_t>(size),
                   referenceMs);

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        std::cout << '\n';
    }
    return 0;
}
