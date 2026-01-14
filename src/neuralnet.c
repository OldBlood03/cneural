#ifndef NEURALNET
#define NEURALNET

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "activations.h"

typedef float (*activation_ft)(float x);
typedef void  (*output_activation_ft)(
        const float *in_layer,
        unsigned int len_in_layer,
        float *out_layer,
        unsigned int len_out_layer
        );

typedef struct {
    float *arr;
    unsigned int rows;
    unsigned int cols;
} matrix_t;

typedef struct {
    matrix_t matrix;
    float *activations;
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

    unsigned int matrix_memory_len = structure[0];
    for (unsigned int i = 1; i < len; i++){
        unsigned int prev = matrix_memory_len;
        matrix_memory_len += structure[i] * structure[i-1];
        assert(prev <= matrix_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < matrix_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int activatons_memory_len = 0;
    for (unsigned int i = 0; i < len; i++){
        unsigned int prev = activatons_memory_len;
        activatons_memory_len += structure[i];
        assert(prev <= activatons_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < activatons_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    float *matrix_memory     = malloc(sizeof (float) * matrix_memory_len);
    layer_t *layer_memory    = malloc(sizeof(layer_t) * len);
    float *activatons_memory = malloc(sizeof(float) * activatons_memory_len);

    assert(matrix_memory);
    assert(layer_memory);
    assert(activatons_memory);

    const layer_t input = (layer_t) { 
        .matrix = (matrix_t){.arr = &matrix_memory[0], 
            .rows = structure[0],
            .cols = 1,
        },
        .activations = &activatons_memory[0]
    };

    layer_memory[0] = input;

    for (unsigned int i = 1; i < len; i++){
        layer_t *prev = &layer_memory[i-1];
        layer_memory[i] = (layer_t) {
            .matrix = (matrix_t) {&prev->matrix.arr[prev->matrix.rows*prev->matrix.cols],
                .rows = structure[i],
                .cols = prev->matrix.rows
            },
            .activations = &prev->activations[prev->matrix.rows]
        };
    }

    return (network_t) {
        .layers = layer_memory,
        .len = len, //ex. in inc. out
        .output_activation = softmax,
        .layer_activation = sigma,
    };
}

void DestroyNetwork (network_t network){
}

static void MatMul(matrix_t left, matrix_t right, matrix_t *output){
    const unsigned int rows = left.rows;
    const unsigned int cols = right.cols;
    output->cols = cols;
    output->rows = rows;
    memset(output->arr, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < left.cols; i++) {
        for (unsigned int j = 0; j < left.rows; j++) {
            for (unsigned int k = 0; k < right.rows; k++) {
                output->arr[i * cols + k] += left.arr[i * cols + j] * right.arr[k * cols + j];
            }
        }
    }
}

void ForwardPass(network_t network, float *data) {
    layer_t *input = &network.layers[0];

    const unsigned int icols = input->matrix.cols;
    const unsigned int irows = input->matrix.rows;
    assert(icols == 1 && "unexpected thickness from the input layer, max cols == 1");

    size_t capacity[2] = {irows * sizeof(float), irows * sizeof(float)};
    float *buffers[2];

    assert((buffers[0] = malloc(capacity[0])));
    assert((buffers[1] = malloc(capacity[1])));

    //rlly? dual buffering on matmul??????
    matrix_t obuff[2] = { 
        {
            .arr = buffers[0],
            .rows = irows,
            .cols = icols
        },
        {
            .arr = buffers[1],
            .rows = irows,
            .cols = icols
        }
    };

    for (unsigned int i = 0; i < irows; i++){
            input->matrix.arr[i] = data[i];
            input->activations[i] = data[i];
            obuff[0].arr[i] = data[i];
    }

    for (unsigned int i = 1; i < network.len; i++){
        size_t memory_required = network.layers[i].matrix.rows * network.layers[i].matrix.cols * sizeof(float);

        const unsigned int store_index = i % 2;
        const unsigned int use_index = (i+1) % 2;

        if (capacity[store_index] < memory_required) {
            capacity[store_index] = memory_required;
            assert(realloc(buffers[store_index], memory_required));
        }

        layer_t layer = network.layers[i];
        matrix_t left = layer.matrix;
        matrix_t right = obuff[use_index];
        matrix_t *store = &obuff[store_index];
        store->rows = left.rows;
        store->cols = right.cols;

        MatMul(left, right, store);
        for (unsigned int j = 0; j < store->rows; j++){
            store->arr[j] = network.layer_activation(store->arr[j]);
        }
        memcpy(layer.activations, store->arr, layer.matrix.rows * sizeof(float));
    }
}

//float Gradient(network_t network, float *data) {
//
//}

//void PrintNetwork(network_t network) {
//    widest_part 
//    printf
//}
#endif //NEURALNET
