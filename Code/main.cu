#include <fstream>
#include <cstdio>
#include "stb_image_write.h"
#include <cuda_runtime.h>

__global__ void mandelbrot1(int width, int height, int maxIter, int* output)
{
    //determine which pixel this thread is responsible for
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
}

__global__ void mandelbrot2(int width, int height, int maxIter, int* output, int* nextPixel)
{
    //built in lock and unlock for adding in CUDA
    int pixel = atomicAdd(nextPixel, 1);


    while (pixel < width * height){
        int x = pixel % width;
        int y = pixel / height;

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
            //calculations for blue to purple gradient (0,0,255) - (128,0,255)
            output[pixel * 3] = (unsigned char)(128.0f * ((float)iter / maxIter));
            output[pixel * 3 + 1] = 0;
            output[pixel * 3 + 2]  = 255;
        }

        pixel = atomicAdd(nextPixel, 1);
    }
}

int main()
{
    //Image dimensions
    int width = 640;
    int height = 480;
    int maxIterations = 256;

    int nextpixel = 0;

    //GPU memory
    int* gpu_iterations;
    cudaMalloc(&gpu_iterations, width * height * sizeof(int));
    cudeMalloc(&gpu_nextpixel, sizeof(int));
    cudaMemset(gpu_nextpixel, 0, sizeof(int));

    //4 threads for x, 4 threads for y (16 total) - makes it easier to identify threads via index
    //dim3 threadsPerBlock(4, 4);
    
    //the plus threadsPerBlock ensures that the division is 'rounded up'
    //this is for seperating the pixels up so each thread only handles 1 pixel
    //will likely remove and change
    //dim3 blocksPerGrid((width+threadsPerBlock.x - 1) / threadsPerBlock.x, (height + threadsPerBlock.y - 1) / threadsPerBlock.y);
    

    //launch kernel
    //mandelbrot1<<<blocksPerGrid, threadsPerBlock>>>(width, height, maxIterations, gpu_iterations);
    mandelbrot2<<<1, 16>>>(width, height, maxIterations, gpu_iterations); // rewrite so threads check multiple pixels
    cudaDeviceSynchronize();

    //convert iterations into color - RGB so width * height * 3
    unsigned char* gpu_image; //unsigned char has values 0-255
    cudaMalloc(&gpu_image, width * height * 3 * sizeof(unsigned char));
    cudaMemset(gpu_nextpixel, 0, sizeof(int));

    coloring<<<1,16>>>(width, height, maxIterations, gpu_iterations, gpu_image, gpu_nextpixel);
    cudaDeviceSynchronize();

    unsigned char* image = new unsigned char[width * height * 3];
    cudaMemcpy(image, gpu_image, width * height * 3 * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    if(!stbi_write_png("mandelbrot.png", width, height, 3, image, width * 3))
    {
        printf("Failed to print\n");
    }
}