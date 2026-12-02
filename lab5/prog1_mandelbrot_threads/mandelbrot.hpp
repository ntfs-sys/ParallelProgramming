#pragma once
#include <cstddef>

// Сигнатуры совпадают со стартовым кодом CS149 asst1 (prog1_mandelbrot_threads).
void mandelbrotSerial(float x0, float y0, float x1, float y1, int width, int height,
                      int startRow, int totalRows, int maxIterations, int output[]);

enum class Decomposition { Blocks, Interleaved };

// Возвращает время работы каждого потока (мс) через threadMs (размер >= numThreads).
void mandelbrotThread(int numThreads, Decomposition mode, float x0, float y0, float x1, float y1,
                      int width, int height, int maxIterations, int output[], double threadMs[]);
