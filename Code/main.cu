#include <fstream>
#include <cstdio>
#include <cuda_runtime.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

//Compile: nvcc main.cu
//Run: ./a.out

/*Note: Section of code are commented out, these sections were for illustrating another way of doing the calulations,
      However, the method didn't allow for precise control over the number of threads, so it was removed from use.
*/

/* __global__ void mandelbrot1(int width, int height, int maxIter, int* output)
{
    //determine which pixel this thread is responsible for - 1 thread per pixel
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    //Inside the image
    if (x >= width || y >= height)
        return;

    float cR = (x - width / 2.0f) * 4.0f / width;
    float cI = (y - height / 2.0f) * 4.0f / width;

    //initialize the z
    float zR = 0.0f;
    float zI = 0.0f;

    int iterations = 0;

    //Perform the iterations
    while (zR * zR + zI * zI <= 4.0f && iterations < maxIter){
        float newR = zR * zR - zI * zI + cR;
        float newI = 2.0f * zR * zI + cI;

        zR = newR;
        zI = newI;

        iterations++;
    }

    output[y*width + x] = iterations;
} */

__global__ void mandelbrot2(int width, int height, int maxIter, int* output, int* nextPixel)
{
    //built in lock and unlock for adding in CUDA
    int pixel = atomicAdd(nextPixel, 1);

    while (pixel < width * height){
        //checkpoint for larger dimensions - to prove the calculations are still happening
        if(pixel % width == 0 && pixel / width % 1000 == 0)
            printf("Row: %d\n", pixel/width);

        int x = pixel % width;
        int y = pixel / width;

        float cR = (x - width / 2.0f) * 4.0f / width;
        float cI = (y - height / 2.0f) * 4.0f / width;

        //initialize the z
        float zR = 0.0f;
        float zI = 0.0f;

        int iterations = 0;

        /* Mandelbrot Set Explination:
            Defined by the function: Z(n+1) = Z(n)^2 + C
            zR and zI are the real and imaginary parts of the complex number Z(n)
                Z(n) = zR + zI * i
            cR and cI are the real and imaginary parts of the complex number C
                C = cR + cI * i
            
            The escape condition is Z(n) > 2, which is equivalent to zR^2 + zI^2 > 4
        */

        //Perform the iterations
        while (zR * zR + zI * zI <= 4.0f && iterations < maxIter){

            float newR = zR * zR - zI * zI + cR;
            float newI = 2.0f * zR * zI + cI;

            zR = newR;
            zI = newI;

            iterations++;
        }

        output[y*width + x] = iterations;

        pixel = atomicAdd(nextPixel, 1);
    }
}

__global__ void coloring(int width, int height, int maxIter, int* iterations, unsigned char* output, int* nextPixel)
{
    int pixel = atomicAdd(nextPixel, 1);

    while (pixel < width * height){
        int iter = iterations[pixel];

        if (iter == maxIter){
            output[pixel * 3] = 0;
            output[pixel * 3 + 1] = 0;
            output[pixel * 3 + 2] = 0;
        }
        else{
            //general coloring formula
            output[pixel * 3] = iter % 256;
            output[pixel * 3 + 1] = (iter * 5) % 256;
            output[pixel * 3 + 2]  = (iter * 10) % 256;
        }

        pixel = atomicAdd(nextPixel, 1);
    }
}

int main()
{
    //Image dimensions
    int width = 12000;
    int height = 9000;
    int maxIterations = 10000;
    int threads = 1;


    //GPU memory
    int* gpu_iterations;
    int* gpu_nextpixel;
    cudaMalloc(&gpu_iterations, width * height * sizeof(int));
    cudaMalloc(&gpu_nextpixel, sizeof(int));
    cudaMemset(gpu_nextpixel, 0, sizeof(int));

    //4 threads for x, 4 threads for y (16 total) - makes it easier to identify threads via index
    //dim3 threadsPerBlock(4, 4);

    //the plus threadsPerBlock ensures that the division is 'rounded up'
    //this is for seperating the pixels up so each thread only handles 1 pixel
    //dim3 blocksPerGrid((width+threadsPerBlock.x - 1) / threadsPerBlock.x, (height + threadsPerBlock.y - 1) / threadsPerBlock.y);
    
    //printf("Before first kernel\n");s
    //launch kernel
    //mandelbrot1<<<blocksPerCall, threadsPerBlock>>>(width, height, maxIterations, gpu_iterations);
    mandelbrot2<<<1, threads>>>(width, height, maxIterations, gpu_iterations, gpu_nextpixel); // rewrite so threads check multiple pixels
    cudaDeviceSynchronize();

    //printf("After first kernel\n");

    //convert iterations into color - RGB so width * height * 3
    unsigned char* gpu_image; //unsigned char has values 0-255
    cudaMalloc(&gpu_image, width * height * 3 * sizeof(unsigned char));
    cudaMemset(gpu_nextpixel, 0, sizeof(int));

    coloring<<<1, threads>>>(width, height, maxIterations, gpu_iterations, gpu_image, gpu_nextpixel);
    cudaDeviceSynchronize();

    //printf("After second kernel\n");

    unsigned char* image = new unsigned char[width * height * 3];
    cudaMemcpy(image, gpu_image, width * height * 3 * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    //printf("Memory into CPU\n");

    //comes from stb_image_write.h - writes the image to a file
    if(!stbi_write_png("mandelbrot.png", width, height, 3, image, width * 3)){
        printf("Failed to print image\n");
    }
    else{
        printf("Printed image\n");
    }
}