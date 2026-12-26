NOOR: your part in plain words (read it, then write your own note)



Your files: vectorized.py and compare.py



1\. WHAT YOUR CODE DOES

Gravity needs every particle to be compared with every particle.

The pure Python version does this with two loops, one pair at a time.

Your version does a whole group of pairs at once using NumPy

"broadcasting": one line of code works on a whole table of numbers.

NumPy runs those loops inside fast compiled code, not in Python.



2\. WHY BLOCKS OF 500 (BLOCK\_SIZE = 500)

Doing all particles at once makes a table of N x N x 3 numbers.

At N = 8000 that is about 1.5 GB for one array alone, and the code

needs several of them. The laptop has 7.5 GB of RAM.

So the code takes 500 particles at a time. The biggest table is then

about 96 MB. The answer is the same, only the memory use is smaller.



3\. THE LINES, IN ORDER (for each block of 500 particles)

diff   = arrows from each particle in the block to all N particles

dist2  = squared distance + eps squared (the softening)

inv    = dist2 to the power -1.5  (how the pull fades with distance)

weighted = inv times each other particle's mass

acc    = G times the sum of (arrow x weighted) over the other particles



4\. WHAT COMPARE.PY DOES

It calculates the accelerations with the pure Python version and with

numpy, numba\_serial and numba\_parallel, for N = 100, 1000 and 2000.

It takes the biggest difference between each one and pure Python.

It prints PASS if that difference is below 1e-9.

Our results: numpy differs by about 1e-16 and Numba by 0.

The tiny difference is only because the additions happen in a

different order.



5\. NUMBERS TO REMEMBER (N = 4000)

Pure Python 10.35 s, NumPy 2.08 s, Numba serial 0.146 s.

NumPy is about 5 times faster than Python, but Numba is about

14 times faster than NumPy. NumPy builds big temporary tables and

reads memory several times, so it is slower than the compiled loop.



6\. A QUESTION YOU MAY GET

"Why is NumPy faster than your loops?"

It does the looping inside compiled code over a whole array at once.

