# NewRepo
# CUDA Mandelbrot Fractal Generator
This program generates an image of the Mandelbrot set on an NVIDIA GPU using CUDA and reports how long each stage took. For each pixel, the program repeats Z(n+1) = Z(n)^2 + C, starting from Z = 0, where C is the pixel's position on the complex plane. If |Z| goes above 2, the point has "escaped" and we record how many iterations it took.
## How to build and run
    cd Code
    nvcc main.cu -o mandelbrot
    ./mandelbrot
On Google Colab (Tesla T4), compile with `nvcc -arch=sm_75 main.cu -o mandelbrot`.
## Results
All runs use 10,000 max iterations
### Test 1: 1 to 64 threads (1 block)

| Image size | 1 thread | 16 threads | 32 threads | 64 threads |
| --- | --- | --- | --- | --- |
| 800 × 600 | 10 s | 1 s | 0.6 s | 0.5 s |
| 3200 × 2400 | 155 s | 11 s | 6 s | 3.5 s |
| 12000 × 9000 | 2,094 s | 148 s | 79 s | 44 s |

### Test 2: 64 threads vs 262,144 threads, run on NVIDIA Tesla T4 (Google Colab)

| Image size | 64 threads (1 × 64) | 262,144 threads (1024 × 256) | Speedup |
| --- | --- | --- | --- |
| 800 × 600 | 385.9 ms | 7.0 ms | 55× |
| 3200 × 2400 | 4,665.1 ms | 50.6 ms | 92× |
| 12000 × 9000 | 88,307.0 ms | 675.6 ms | 131× |

The two tests were run on different GPUs, so their times shouldn't be compared directly. Speedup grows with image size because larger images have more work to spread across threads.

## Team
- Ruth Fantahun
- Savanna Meyer
