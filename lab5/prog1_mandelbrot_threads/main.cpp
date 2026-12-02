// Лабораторная работа №5, Program 1 (CS149 asst1): фрактал Мандельброта на std::thread.
//
// Запуск:  ./lab5_prog1 [--view 1|2] [--max-threads N] [--csv файл]
// Для каждого числа потоков 2..max (по умолчанию 8, плюс 16) и для обеих декомпозиций
// (blocks / interleaved) печатает время, ускорение относительно последовательной версии
// и время каждого потока. Результат сверяется с последовательной реализацией.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "mandelbrot.hpp"

namespace {
constexpr int kWidth = 1200, kHeight = 800, kMaxIter = 256, kRuns = 5;

double minTimeMs(auto&& fn) {  // лучшее из kRuns запусков, как в стартовом коде
    double best = 1e30;
    for (int r = 0; r < kRuns; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

void writePPM(const std::string& path, const std::vector<int>& data) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << kWidth << ' ' << kHeight << "\n255\n";
    for (int v : data) {
        // та же идея, что в стартовом ppm.cpp: яркость ~ число итераций
        unsigned char c = static_cast<unsigned char>(std::min(255, v * 255 / kMaxIter));
        unsigned char px[3] = {c, c, c};
        f.write(reinterpret_cast<char*>(px), 3);
    }
}
}  // namespace

int main(int argc, char** argv) {
    int view = 1, maxThreads = 8;
    std::string csvPath;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--view") && i + 1 < argc) view = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-threads") && i + 1 < argc) maxThreads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csvPath = argv[++i];
    }

    float x0 = -2.f, x1 = 1.f, y0 = -1.f, y1 = 1.f;
    if (view == 2) {  // те же параметры, что у --view 2 в стартовом коде
        const float scale = .015f, shiftX = -.986f, shiftY = .30f;
        x0 = x0 * scale + shiftX; x1 = x1 * scale + shiftX;
        y0 = y0 * scale + shiftY; y1 = y1 * scale + shiftY;
    }

    std::vector<int> ref(kWidth * kHeight), out(kWidth * kHeight);
    double serialMs = minTimeMs([&] {
        mandelbrotSerial(x0, y0, x1, y1, kWidth, kHeight, 0, kHeight, kMaxIter, ref.data());
    });
    writePPM("mandelbrot-serial.ppm", ref);
    std::printf("view %d | serial: %.3f ms\n\n", view, serialMs);
    std::printf("%-12s %7s %10s %9s   %s\n", "mode", "threads", "time, ms", "speedup", "per-thread ms");

    std::ofstream csv;
    if (!csvPath.empty()) {
        csv.open(csvPath, std::ios::app);
        csv << "view,mode,threads,time_ms,speedup\n";
    }

    std::vector<int> counts;
    for (int t = 2; t <= maxThreads; ++t) counts.push_back(t);
    if (maxThreads == 8) counts.push_back(16);  // пункт 5 задания

    for (Decomposition mode : {Decomposition::Blocks, Decomposition::Interleaved}) {
        const char* name = mode == Decomposition::Blocks ? "blocks" : "interleaved";
        for (int t : counts) {
            std::vector<double> perThread(static_cast<std::size_t>(t), 0.0);
            double ms = minTimeMs([&] {
                std::fill(out.begin(), out.end(), -1);
                mandelbrotThread(t, mode, x0, y0, x1, y1, kWidth, kHeight, kMaxIter, out.data(),
                                 perThread.data());
            });
            if (out != ref) {
                std::printf("ERROR: result mismatch (%s, %d threads)\n", name, t);
                return 1;
            }
            double speedup = serialMs / ms;
            std::printf("%-12s %7d %10.3f %8.2fx   ", name, t, ms, speedup);
            for (double v : perThread) std::printf("%.1f ", v);
            std::printf("\n");
            if (csv) csv << view << ',' << name << ',' << t << ',' << ms << ',' << speedup << '\n';
        }
        std::printf("\n");
    }
    std::printf("All outputs match the serial reference.\n");
    return 0;
}
