G = 1.0
EPS = 0.05
DT = 0.001
SEED = 42
DTYPE = "float64"

THREADS = [1, 2, 4, 8]
STRONG_N = [1000, 2000, 4000, 8000]
WEAK_N0 = 4000
REPEATS = 5
CSV_PATH = "results/results.csv"
CSV_HEADER = ["experiment", "backend", "n", "threads", "run", "seconds"]
