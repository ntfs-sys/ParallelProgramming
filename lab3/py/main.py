"""Верификация lab3 (и lab4): сравнивает результат C++ программы с numpy-эталоном A @ B.

Примеры:
    python main.py --data ../../lab1/data --out ../result          # lab3, матрицы из lab1
    python main.py --data ../data --out ../data/result             # если данные лежат рядом
"""
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data", help="папка с m{N}_1.txt / m{N}_2.txt")
parser.add_argument("--out", default="result", help="папка с result{N}.txt")
parser.add_argument("--sizes", type=int, nargs="*", default=[200, 400, 800, 1200, 1600, 2000])
args = parser.parse_args()

data, out = Path(args.data), Path(args.out)
failed = False
for n in args.sizes:
    try:
        a = np.loadtxt(data / f"m{n}_1.txt", dtype=np.int64).reshape(n, n)
        b = np.loadtxt(data / f"m{n}_2.txt", dtype=np.int64).reshape(n, n)
        c = np.loadtxt(out / f"result{n}.txt", dtype=np.int64, comments="#").reshape(n, n)
        ok = np.array_equal(a @ b, c)
        failed |= not ok
        print(f"[{n}x{n}] {'OK' if ok else 'FAIL'}")
    except FileNotFoundError as e:
        print(f"[{n}x{n}] skip ({e})")

raise SystemExit(1 if failed else 0)
