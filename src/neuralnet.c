#include <math.h>
#include "activations.h"

#ifndef NEURALNET
#define NEURALNET

typedef float (*activation_ft)(float x);
typedef void  (*output_activation_ft)(
        const float *in_layer,
        unsigned int len_in_layer,
        float *out_layer,
        unsigned int len_out_layer
        );

typedef struct {
    float *matrix;
    unsigned int rows;
    unsigned int cols;
} layer_t;

typedef struct {
    layer_t *layers;
    unsigned int len;
    activation_ft layer_activation;
    output_activation_ft output_activation;
} network_t;

network_t CreateNetwork(unsigned int *structure, unsigned int len) {
    unsigned int ninout = 2;
    assert(len >= ninout && "need structure to have length >= 2, for in out layers");
    unsigned int cumsum = structure[0];

    for (unsigned int i = 1; i < len; i++){
        unsigned int prev = cumsum;
        cumsum += structure[i] * structure[i-1];
        assert(prev <= cumsum && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < cumsum && "cannot have a 0 node layer, does not make sense");
    }

    float *matrix_memory  = malloc(sizeof (float) * cumsum);
    layer_t *layer_memory = malloc(sizeof(layer_t) * len);
    assert(matrix_memory);
    assert(layer_memory);

    const layer_t input = (layer_t) { 
        .matrix = &matrix_memory[0],
        .rows = structure[0],
        .cols = 1,
    };

    layer_memory[0] = input;

    for (unsigned int i = 1; i < len; i++){
        layer_t *prev = &layer_memory[i-1];
        layer_memory[i] = (layer_t) {
            .matrix = &prev->matrix[prev->rows*prev->cols],
            .rows = structure[i],
            .cols = prev->rows,
        };
    }

    return (network_t) {
        .layers = layer_memory,
        .depth = len, //ex. in inc. out
        .output_activation = softmax,
        .layer_activation = sigma,
    };
}

static layer_t MatMul(layer_t left, layer_t right){
    
    float *matrix = calloc (left.rows * right.cols, sizeof(float));
    const unsigned int rows = left.rows;
    const unsigned int cols = right.cols;

    for (unsigned int i = 0; i < left.cols; i++) {
        for (unsigned int j = 0; j < left.rows; j++) {
            for (unsigned int k = 0; k < right.rows; k++) {
                matrix[i * cols + k] += left.matrix[i * cols + j] * right.matrix[k * cols + j];
            }
        }
    }

    return (layer_t) {.matrix = matrix, .rows = rows, .cols = cols};
}

float ForwardPass(network_t network, float *data) {
    for (unsigned int i; i < network.len; i++){

    }
    return 

}

//
//float Gradient(network_t network, float *data) {
//
//}

//void PrintNetwork(network_t network) {
//    widest_part 
//    printf
//}
#endif //NEURALNET
