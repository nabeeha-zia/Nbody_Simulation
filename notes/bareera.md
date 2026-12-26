parallel.py
My part (parallel.py) uses Numba to compile the all-pairs gravity calculation to machine code, with a serial version on one core and a parallel version that splits the particles across threads using prange, giving identical results and up to about 5.7x speedup at 8 threads.



