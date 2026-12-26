AYESHA NOTES



My Files



My files are benchmark.py, plots.py, animate.py, and the results folder.



What My Part Does



The benchmark.py file measures the execution time of different N-body simulation backends using different particle counts and thread configurations. The plots.py file creates graphs for execution time, speedup, parallel efficiency, and weak scaling, while animate.py creates a 3D rotating disk animation showing particle movement.



What the Benchmark Runs



The benchmark runs three experiments: baseline, strong scaling, and weak scaling. In baseline testing, different backends are compared; in strong scaling, the particle count stays fixed while the number of threads changes; in weak scaling, both particle count and threads increase together to maintain approximately constant work per thread.



How I Made the Timings Reliable



The benchmark uses warm-up runs, repeated measurements, median timings, a 30-second cooldown between experiments, and E-core CPU pinning to make timing results more consistent.



What the Results Showed



The speedup graph shows how performance changes when the simulation uses 8 threads instead of one. The weak-scaling graph shows how efficiency changes as both particle count and thread count increase. Exact speedup and weak-scaling values should be taken from results.csv.



What I Learned



I learned how to benchmark parallel programs, compare different implementations, analyze performance using graphs, and visualize an N-body simulation using 3D animation.

