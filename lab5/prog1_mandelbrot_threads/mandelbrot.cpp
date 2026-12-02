#include <algorithm>
#include "mandelbrot.hpp"

#include <chrono>
#include <thread>
#include <vector>

static inline int mandel(float c_re, float c_im, int count) {
    float z_re = c_re, z_im = c_im;
    int i;
    for (i = 0; i < count; ++i) {
        if (z_re * z_re + z_im * z_im > 4.f) break;
        float new_re = z_re * z_re - z_im * z_im;
        float new_im = 2.f * z_re * z_im;
        z_re = c_re + new_re;
        z_im = c_im + new_im;
    }
    return i;
}

// Считает строки [startRow, startRow + totalRows) с шагом 1.
void mandelbrotSerial(float x0, float y0, float x1, float y1, int width, int height,
                      int startRow, int totalRows, int maxIterations, int output[]) {
    float dx = (x1 - x0) / static_cast<float>(width);
    float dy = (y1 - y0) / static_cast<float>(height);
    int endRow = startRow + totalRows;
    for (int j = startRow; j < endRow; ++j)
        for (int i = 0; i < width; ++i) {
            float x = x0 + static_cast<float>(i) * dx;
            float y = y0 + static_cast<float>(j) * dy;
            output[j * width + i] = mandel(x, y, maxIterations);
        }
}

namespace {
struct WorkerArgs {
    float x0, x1, y0, y1;
    int width, height;
    int maxIterations;
    int* output;
    int threadId, numThreads;
    Decomposition mode;
    double* elapsedMs;
};

void workerThreadStart(WorkerArgs* a) {
    auto t0 = std::chrono::steady_clock::now();

    if (a->mode == Decomposition::Blocks) {
        // Пункты 1-2: пространственная декомпозиция — каждому потоку непрерывный блок строк.
        int base = a->height / a->numThreads;
        int rem = a->height % a->numThreads;
        int start = a->threadId * base + std::min(a->threadId, rem);
        int rows = base + (a->threadId < rem ? 1 : 0);
        mandelbrotSerial(a->x0, a->y0, a->x1, a->y1, a->width, a->height, start, rows,
                         a->maxIterations, a->output);
    } else {
        // Пункт 4: строки раздаются по кругу (поток t берёт строки t, t+T, t+2T, ...).
        // Тяжёлые строки в центре изображения равномерно размазываются по потокам,
        // синхронизация не нужна — потоки пишут в непересекающиеся строки.
        for (int row = a->threadId; row < a->height; row += a->numThreads)
            mandelbrotSerial(a->x0, a->y0, a->x1, a->y1, a->width, a->height, row, 1,
                             a->maxIterations, a->output);
    }

    auto t1 = std::chrono::steady_clock::now();
    a->elapsedMs[a->threadId] = std::chrono::duration<double, std::milli>(t1 - t0).count();
}
}  // namespace

void mandelbrotThread(int numThreads, Decomposition mode, float x0, float y0, float x1, float y1,
                      int width, int height, int maxIterations, int output[], double threadMs[]) {
    std::vector<std::thread> workers;
    std::vector<WorkerArgs> args(static_cast<std::size_t>(numThreads));

    for (int i = 0; i < numThreads; ++i) {
        args[i] = {x0, x1, y0, y1, width, height, maxIterations, output, i, numThreads, mode, threadMs};
    }
    // Поток 0 — главный, остальные запускаем отдельно (как в стартовом коде).
    for (int i = 1; i < numThreads; ++i) workers.emplace_back(workerThreadStart, &args[i]);
    workerThreadStart(&args[0]);
    for (auto& w : workers) w.join();
}
