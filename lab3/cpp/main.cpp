// Лабораторная работа №3: перемножение квадратных матриц, MPI.
//
// Схема: процесс 0 читает (или генерирует) A и B -> строки A раздаются процессам
// через MPI_Scatterv, B рассылается целиком через MPI_Bcast -> каждый процесс считает
// свою горизонтальную полосу C -> MPI_Gatherv собирает результат на процессе 0.
// Число строк на процесс считается честно (N не обязано делиться на P).
//
// Запуск:
//   mpirun -np 4 ./lab3 [--data DIR] [--out DIR] [--sizes 200,400,...] [--reps 3]
//                       [--csv файл] [--write]
//   --data   где лежат m{N}_1.txt / m{N}_2.txt (если файлов нет — сгенерируются и сохранятся)
//   --out    куда писать result{N}.txt при --write (по умолчанию ./result)
//   --write  записать результат (нужно для верификации py/main.py, достаточно одного запуска)
#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool loadVector(std::vector<int>& vec, const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return false;
    int number;
    while (file >> number) vec.push_back(number);
    return true;
}

void saveVector(const std::vector<int>& vec, const std::string& path) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Error open file: " + path);
    for (int x : vec) file << x << '\n';
}

std::vector<int> generateRandomMatrix(std::size_t count, unsigned seed, int lo = 0, int hi = 100) {
    std::mt19937 gen(seed);  // фиксированный seed: на кластере и дома получатся одинаковые данные
    std::uniform_int_distribution<int> dist(lo, hi);
    std::vector<int> m(count);
    for (auto& x : m) x = dist(gen);
    return m;
}

// Формат совпадает с lab1, поэтому numpy читает его через comments='#'
void writeResult(const std::vector<long long>& c, const std::string& path, int n, double timeMs) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Error open file: " + path);
    file << "#Execution time: " << timeMs << " ms\n";
    file << "#Number of matrix elements: " << static_cast<long long>(n) * n << "\n\n";
    char buf[32];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            std::snprintf(buf, sizeof buf, "%12lld", c[static_cast<std::size_t>(i) * n + j]);
            file << buf;
        }
        file << '\n';
    }
}

// То же ядро i-k-j, что в lab1/lab2, но для полосы из `rows` строк.
void multiplyStrip(const int* a, const int* b, long long* c, int rows, int n) {
    std::fill(c, c + static_cast<std::size_t>(rows) * n, 0LL);
    for (int i = 0; i < rows; ++i)
        for (int k = 0; k < n; ++k) {
            long long aik = a[static_cast<std::size_t>(i) * n + k];
            for (int j = 0; j < n; ++j)
                c[static_cast<std::size_t>(i) * n + j] += aik * b[static_cast<std::size_t>(k) * n + j];
        }
}

std::vector<int> parseSizes(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stoi(tok));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procs);

    std::string dataDir = "data", outDir = "result", csvPath;
    std::vector<int> sizes = {200, 400, 800, 1200, 1600, 2000};
    int reps = 3;
    bool write = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--data") && i + 1 < argc) dataDir = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) outDir = argv[++i];
        else if (!std::strcmp(argv[i], "--sizes") && i + 1 < argc) sizes = parseSizes(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csvPath = argv[++i];
        else if (!std::strcmp(argv[i], "--write")) write = true;
    }

    if (rank == 0) {
        std::printf("MPI matrix multiplication, processes = %d, reps = %d\n", procs, reps);
        std::printf("%-8s | %-6s | %-14s | %-14s\n", "Size", "Procs", "Total, ms", "Compute, ms");
        std::printf("---------+--------+----------------+---------------\n");
    }

    for (int n : sizes) {
        const std::size_t nn = static_cast<std::size_t>(n) * n;
        std::vector<int> a, b(nn);

        if (rank == 0) {
            auto path = [&](int idx) { return dataDir + "/m" + std::to_string(n) + "_" + std::to_string(idx) + ".txt"; };
            std::vector<int> bb;
            bool loaded = loadVector(a, path(1)) && loadVector(bb, path(2));
            if (loaded && (a.size() != nn || bb.size() != nn)) {
                std::fprintf(stderr, "Wrong element count in %s files for N=%d\n", dataDir.c_str(), n);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            if (!loaded) {
                a = generateRandomMatrix(nn, 1000u + static_cast<unsigned>(n));
                bb = generateRandomMatrix(nn, 2000u + static_cast<unsigned>(n));
                saveVector(a, path(1));
                saveVector(bb, path(2));
            }
            b = bb;
        }

        // Раскладка строк: первые (n % procs) процессов получают на строку больше
        std::vector<int> counts(static_cast<std::size_t>(procs)), displs(static_cast<std::size_t>(procs));
        std::vector<int> cCounts(static_cast<std::size_t>(procs)), cDispls(static_cast<std::size_t>(procs));
        int offset = 0;
        for (int r = 0; r < procs; ++r) {
            int rows = n / procs + (r < n % procs ? 1 : 0);
            counts[r] = rows * n;
            displs[r] = offset;
            offset += rows * n;
        }
        const int myRows = counts[rank] / n;

        std::vector<int> aStrip(static_cast<std::size_t>(myRows) * n);
        std::vector<long long> cStrip(static_cast<std::size_t>(myRows) * n);
        std::vector<long long> c;
        if (rank == 0) c.resize(nn);

        double sumTotal = 0.0, sumComp = 0.0;
        for (int rep = 0; rep < reps; ++rep) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();

            MPI_Scatterv(a.data(), counts.data(), displs.data(), MPI_INT, aStrip.data(), counts[rank],
                         MPI_INT, 0, MPI_COMM_WORLD);
            MPI_Bcast(b.data(), static_cast<int>(nn), MPI_INT, 0, MPI_COMM_WORLD);

            double c0 = MPI_Wtime();
            multiplyStrip(aStrip.data(), b.data(), cStrip.data(), myRows, n);
            double c1 = MPI_Wtime();

            MPI_Gatherv(cStrip.data(), counts[rank], MPI_LONG_LONG, c.data(), counts.data(), displs.data(),
                        MPI_LONG_LONG, 0, MPI_COMM_WORLD);
            double t1 = MPI_Wtime();

            // Время задачи = время самого медленного процесса
            double local[2] = {t1 - t0, c1 - c0}, global[2] = {0, 0};
            MPI_Reduce(local, global, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            sumTotal += global[0];
            sumComp += global[1];
        }

        if (rank == 0) {
            double totalMs = sumTotal / reps * 1000.0, compMs = sumComp / reps * 1000.0;
            std::printf("%-8d | %-6d | %-14.2f | %-14.2f\n", n, procs, totalMs, compMs);
            std::fflush(stdout);
            if (!csvPath.empty()) {
                bool fresh = !fs::exists(csvPath);
                std::ofstream csv(csvPath, std::ios::app);
                if (fresh) csv << "N,procs,reps,total_ms,compute_ms\n";
                csv << n << ',' << procs << ',' << reps << ',' << totalMs << ',' << compMs << '\n';
            }
            if (write) writeResult(c, outDir + "/result" + std::to_string(n) + ".txt", n, totalMs);
        }
    }

    MPI_Finalize();
    return 0;
}
