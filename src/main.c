#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#define CNEURAL_IMPLEMENTATION
#include "cneural.h"
#include "mnist.h"

#define IMAGE_SIZE 28*28
#define OUTPUT_SIZE 10
#define NLAYERS 4

int main (void) {
    unsigned int layer_node_counts[NLAYERS] = {
        IMAGE_SIZE,
        16,
        16,
        OUTPUT_SIZE
    };

    activation_ft activation_functions[NLAYERS] = {
        SigmoidActivation,
        SigmoidActivation,
        SigmoidActivation,
        SoftmaxActivation,
    };

    derivative_ft derivative_functions[NLAYERS] = {
        SigmoidDerivative,
        SigmoidDerivative,
        SigmoidDerivative,
        SoftmaxDerivative,
    };

    network_structure_t structure = {
        .layer_node_counts = layer_node_counts,
        .nlayers = NLAYERS,
        .activation_functions = activation_functions,
        .derivative_functions = derivative_functions,
        .loss_function = MSELoss,
        .loss_derivative_function = MSEDerivative,
    };

    network_t network = CreateNetwork(structure);
    InitializeWeights(&network, RANDOM);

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

    float learning_rate = 0.1;
    const float learning_rate_annealing = 0.99;

    for (unsigned int i = 0; i < batches; i++)
    {
        printf("--------------\nbatch %d\n", i);
        for (unsigned int j = 0; j < batch_size; j++)
        {
            const int randi = rand()%9999;
            ForwardPass(&network, data[randi]);
            BackPass(&network, y[randi]);
            GradientDescent(&network, learning_rate);
        }
        ForwardPass(&network, data[i]);
        layer_t layer = network.layers[network.nlayers - 1];
        const unsigned int len = layer.rows;
        float *yhat = layer.activations;
        printf("MSE: %0.4f", MSELoss(yhat, y[i], len));
        learning_rate *= learning_rate_annealing;
    }

    
    ForwardPass(&network, data[0]);
    PrintActivations(network);
    printf("should be: 0,0,0,0,0,1,0,0,0,0\n");

    DestroyNetwork(network);
    return 0;
}
