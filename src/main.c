#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#define CNEURAL_IMPLEMENTATION
#include "cneural.h"
#include "mnist.h"

#define IMAGE_SIZE 28*28
#define OUTPUT_SIZE 10

int main (void) {
    unsigned int network_structure[] = {IMAGE_SIZE,16,16,OUTPUT_SIZE};
    network_t network = CreateNetwork(network_structure, sizeof(network_structure) / sizeof(unsigned int));
    gradient_network_t gradient = CreateGradientNetwork(network);

    OneInitializeWeights(&network);

    const unsigned int batches = 1000;
    const unsigned int batch_size = 100;

    //NORMALIZE DATA
    unsigned int n = 9999;
    for (unsigned int i = 0; i < n; i++)
    {
        for (unsigned int j = 0; j < IMAGE_SIZE; j++)
        {
            data[i][j] /= 255;
        }
    }

    for (unsigned int i = 0; i < batches; i++)
    {
        printf("--------------\nbatch %d\n", i);
        for (unsigned int j = 0; j < batch_size; j++)
        {
            const int randi = rand()%9999;
            ForwardPass(&network, data[randi]);
            BackPass(&gradient, network, y[randi]);
            GradientDescent(&network, gradient);
        }
        ForwardPass(&network, data[i]);
        const unsigned int len = network.layers[network.len - 1].rows;
        float *yhat = network.layers[network.len - 1].activations;
        printf("MSE: %0.4f", MSE(yhat, y[i], len));

        //printf("\nyhat:\n");
        //for (unsigned int j = 0; j < len; j++)
        //{
        //    printf("%0.3f ", yhat[j]);
        //}

        //printf("\ny:\n");
        //for (unsigned int j = 0; j < len; j++)
        //{
        //    printf("%0.3f ", y[i][j]);
        //}
    }

    
    ForwardPass(&network, data[0]);
    PrintActivations(network);
    printf("should be: 0,0,0,0,0,1,0,0,0,0\n");

    DestroyNetwork(network);
    DestroyGradient(gradient);
    return 0;
}
