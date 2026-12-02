#!/bin/bash
# Шаблон запуска lab3 на суперкомпьютере «Сергей Королёв» (SLURM).
# ВАЖНО: имена partition / модулей ниже — предположения. Проверь по документации кластера:
#   sinfo               — список партиций
#   module avail        — доступные модули (нужен компилятор + MPI)
#SBATCH --job-name=lab3_mpi
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
##SBATCH --partition=<имя партиции>

# module load gcc openmpi        # <- подставь реальные имена модулей

cd "$SLURM_SUBMIT_DIR"
mpicxx -O2 -std=c++17 cpp/main.cpp -o lab3

DATA=${DATA:-data}               # папка с m{N}_1/2.txt (если пусто — сгенерируются)
CSV=results_mpi.csv

# Один прогон с записью результата — для верификации на Python
mpirun -np 4 ./lab3 --data "$DATA" --out result --reps 1 --write

# Серия экспериментов: число процессов x размеры матриц (внутри программы)
for P in 1 2 4 8 16; do
    mpirun -np "$P" ./lab3 --data "$DATA" --reps 3 --csv "$CSV"
done
# Если mpirun на кластере не используется, замени на:  srun -n "$P" ./lab3 ...
