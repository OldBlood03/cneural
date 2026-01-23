#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include "cneural.h"

static void mat_mul_mat(const mat_t *left, const mat_t *right, mat_t *out)
{
    const unsigned int rows = left->rows;
    const unsigned int cols = right->cols;

    assert(right->rows == left->cols);
    memset(out, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            for (unsigned int k = 0; k < right->rows; k++) 
            {
                out->memory[i * out->cols +  j] += left->memory[i * left->cols +  k] * right->memory[k * right->cols +  j];
            }
        }
    }
}

static void mat_mul_mat_transpose (const mat_t *left, const mat_t *right, mat_t *out)
{
    const unsigned int rows = left->rows;
    const unsigned int cols = right->cols;

    assert(right->rows == left->cols);
    memset(out, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            for (unsigned int k = 0; k < right->rows; k++) 
            {
                out->memory[ i * out->cols +  j] += left->memory[ k * left->cols +  i] * right->memory[ k * right->cols +  j];
            }
        }
    }
}

static void mat_transpose_mul_mat (const mat_t *left, const mat_t *right, mat_t *out) 
{
    const unsigned int rows = left->rows;
    const unsigned int cols = right->cols;

    assert(right->rows == left->cols);
    memset(out, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            for (unsigned int k = 0; k < right->rows; k++) 
            {
                out->memory[ i * out->cols +  j] += left->memory[ i * left->cols +  k] * right->memory[ j * right->cols +  k];
            }
        }
    }
}

static void mat_add_scalar(mat_t *mat, float scalar)
{
    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < mat->cols; j++) 
        {
            mat->memory[ i * mat->cols +  j] += scalar;
        }
    }
}

static void scalar_sub_mat(float scalar, mat_t *mat)
{
    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < mat->cols; j++) 
        {
            mat->memory[i * mat->cols +  j] = scalar - mat->memory[i * mat->cols +  j];
        }
    }
}

static void mat_mul_scalar (float scalar, mat_t *mat)
{

    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < mat->cols; j++) 
        {
            mat->memory[ i * mat->cols +  j] *= scalar;
        }
    }
}

static void mat_assign_mat (mat_t *dst, const mat_t *src){
    assert (dst->rows == src->rows && "trying to assign matrices of incompatible dimensions");
    assert (dst->cols == src->cols && "trying to assign matrices of incompatible dimensions");
    for (unsigned int i = 0; i < dst->rows; i++) 
    {
        for (unsigned int j = 0; j < dst->cols; j++) 
        {
            dst->memory[ i * dst->cols +  j] = src->memory[ i * src->cols +  j];
        }
    }
}

float scaled_random() 
{
    return (float)rand() / RAND_MAX;
}

//ACTIVATIONS

void sigma_activation (layer_t *layer) 
{
    for (unsigned int i = 0; i < layer->activations.rows; i++)
    {
        layer->activations.memory[i] = 1 / (1 + exp(-layer->activations.memory[i]));
    }
}


void relu_activation (layer_t *layer) 
{
    for (unsigned int i = 0; i < layer->activations.rows; i++)
    {
        layer->activations.memory[i] =MAX(layer->activations.memory[i], 0);
    }
}


void softmax_activation (layer_t *layer)
{
    float sum = 0;
    for (unsigned int i = 0; i < layer->activations.rows; i++)
    {
        sum += exp(layer->activations.memory[i]);
    }
    for (unsigned int i = 0; i < layer->activations.rows; i++)
    {
        layer->activations.memory[i] = exp(layer->activations.memory[i]) / sum;
    }
}


//DERIVATIVES

void sigma_prime(const layer_t *layer, mat_t *jacobian)
{
    const unsigned int rows = jacobian->rows;
    const unsigned int cols = jacobian->cols;
    float *m = jacobian->memory;
    memset(m, 0, sizeof(*m) * rows * cols);

    assert(
            (rows == layer->activations.rows) &&
            (cols == layer->activations.rows) &&
            "incompatible jacobian dimensions for layer"
    );

    for (unsigned int i = 0; i < rows; i++)
    {
        float a = layer->activations.memory[i];
        m[i * cols + i] = a * (1 - a);
    }
}


void softmax_prime(const layer_t *layer, mat_t *jacobian)
{
    const unsigned int rows = jacobian->rows;
    const unsigned int cols = jacobian->cols;

    assert(
            (rows == layer->activations.rows) &&
            (cols == layer->activations.rows) &&
            "incompatible jacobian dimensions for layer"
    );


    for (unsigned int i = 0; i < rows; i++)
    {

        for (unsigned int j = 0; j < rows; j++)
        {
            float si = layer->activations.memory[i];
            float sj = layer->activations.memory[j];

            if (i == j) 
            {
                jacobian->memory[i  * jacobian->cols + j] = si * (1 - si);
            }

            else 
            {
                jacobian->memory[i  * jacobian->cols + j] = -si*sj;
            }
        }
    }
}


//LOSS FUNCTIONS

float mse(const mat_t *targets, const mat_t *data) 
{
    const unsigned int rows = targets->rows;
    const unsigned int cols = targets->cols;
    assert(
            (rows == data->rows) &&
            (cols == data->cols) &&
            "dimensions for data and targets"
    );

    float total_err = 0;
    for (unsigned int i = 0; i < rows; i++)
    {
        for (unsigned int j = 0; j < cols; j++)
        {
            const float diff = targets->memory[i * targets->cols +  j] - data->memory[i * data->cols +  j];
            total_err += diff * diff;
        }
    }
    return total_err / (rows * cols);
}

network_t create_network(const network_structure_t *structure) 
{
    assert(structure->nlayers >= 2 && "need structure to have length >= 2, for in out layers");
    unsigned int weight_memory_len = structure->layer_node_counts[0];

    for (unsigned int i = 1; i < structure->nlayers; i++)
    {
        const unsigned int prev = weight_memory_len;
        weight_memory_len += structure->layer_node_counts[i] * structure->layer_node_counts[i-1];
        assert(prev <= weight_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < weight_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int activations_memory_len = 0;
    for (unsigned int i = 0; i < structure->nlayers; i++)
    {
        const unsigned int prev = activations_memory_len;
        activations_memory_len += structure->layer_node_counts[i];
        assert(prev <= activations_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < activations_memory_len && "cannot have a 0 node layer, does not make sense");

    }

    float *weight_memory = malloc(sizeof (float) * weight_memory_len);
    float *activation_memory = malloc(sizeof(float) * activations_memory_len);
    float *pre_activation_memory = malloc(sizeof(float) * activations_memory_len);
    layer_t *layer_memory = malloc(sizeof(layer_t) * structure->nlayers);

    assert(weight_memory);
    assert(activation_memory);
    assert(pre_activation_memory);
    assert(layer_memory);

    network_t network =  {
        .layers = layer_memory,
        .nlayers = structure->nlayers,
    };

    layer_t input = (layer_t) { 
        .weights = (mat_t){
            .memory = &weight_memory[0], 
            .rows = structure->layer_node_counts[0],
            .cols = 1
        },
        .activations = (mat_t){
            .memory = &activation_memory[0],
            .rows = structure->layer_node_counts[0],
            .cols = 1
        },
        .pre_activations = (mat_t){
            .memory = &activation_memory[0],
            .rows = structure->layer_node_counts[0],
            .cols = 1
        },

        .activate = structure->activation_functions[0],
        .prime = structure->prime_functions[0],
    };

    network.layers[0] = input;

    for (unsigned int i = 1; i < structure->nlayers; i++)
    {
        const layer_t *prev = &network.layers[i-1];

        network.layers[i] = (layer_t) { 
            .weights = (mat_t){
                .memory = &weight_memory[prev->weights.rows * prev->weights.cols], 
                .rows = structure->layer_node_counts[i],
                .cols = prev->weights.rows,
            },
            .activations = (mat_t){
                .memory = &activation_memory[prev->activations.rows * prev->activations.cols], 
                .rows = structure->layer_node_counts[i],
                .cols = 1
            },
            .pre_activations = (mat_t){
                .memory = &pre_activation_memory[prev->pre_activations.rows * prev->pre_activations.cols], 
                .rows = structure->layer_node_counts[i],
                .cols = 1
            },

            .activate = structure->activation_functions[i],
            .prime = structure->prime_functions[i],
        };
    }

    return network;
}

void destroy_network (network_t *network)
{
    free(network->layers->pre_activations.memory);
    free(network->layers->activations.memory);
    free(network->layers->weights.memory);
    free(network->layers);
}

void initialize_weights (network_t *network, network_init_mode mode) 
{
    const unsigned int nlayers = network->nlayers;
    for (unsigned int i = 0; i < nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->weights.rows;
        const unsigned int cols = layer->weights.cols;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                switch (mode) {
                    case ONE:
                        layer->weights.memory[j*cols + k] = 1.0f;
                        break;
                    case RANDOM:
                        layer->weights.memory[j*cols + k] = scaled_random();
                        break;
                }
            }
        }
    }
}

void forward(network_t *network, const mat_t *data)
{
    layer_t *input = &network->layers[0];
    assert(input->weights.cols == 1 && "unexpected thickness from the input layer, max cols == 1");
    assert(data->cols == 1 && "this function is only meant to handle 1 training example at a time");

    mat_assign_mat(&input->activations, data);
    mat_assign_mat(&input->pre_activations, data);

    for (unsigned int i = 1; i < network->nlayers; i++)
    {
        layer_t *out_layer = &network->layers[i];
        const layer_t *in_layer =  &network->layers[i-1];

        mat_mul_mat(&out_layer->weights, &in_layer->activations, &out_layer->activations);
        mat_assign_mat(&out_layer->pre_activations, &out_layer->activations);
        out_layer->activate(out_layer);
    }
}

grad_network_t create_grad_network(const network_t *network) 
{
    assert(network->nlayers >= 2 && "should have separate input and output layers at least");

    unsigned int dcdw_memory_len = 0;
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        const unsigned int prev = dcdw_memory_len;
        const layer_t *layer = &network->layers[i];
        dcdw_memory_len += layer->weights.rows * layer->weights.cols; 
        assert(prev <= dcdw_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < dcdw_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int dcdz_memory_len = 0;
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        const unsigned int prev = dcdz_memory_len;
        const layer_t *layer = &network->layers[i];
        dcdz_memory_len += layer->weights.rows; 
        assert(prev <= dcdz_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < dcdz_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    float *dcdw_memory = malloc(sizeof(float) * dcdw_memory_len);
    float *dcdz_memory = malloc(sizeof(float) * dcdz_memory_len);
    grad_layer_t *layer_memory = malloc(sizeof(grad_layer_t) * network->nlayers);

    assert(dcdw_memory);
    assert(dcdz_memory);
    assert(layer_memory);

    grad_network_t gradient = {
        .layers = layer_memory,
        .nlayers = network->nlayers
        };

    grad_layer_t input = (grad_layer_t) { 
        .dcdw = (mat_t){
            .memory = dcdw_memory,
            .rows = network->layers[0].weights.rows,
            .cols = network->layers[0].weights.cols,
        },
        .dcdz = (mat_t){
            .memory = dcdz_memory,
            .rows = network->layers[0].activations.rows,
            .cols = network->layers[0].activations.cols,
        }
    };

    gradient.layers[0] = input;

    for (unsigned int i = 1; i < gradient.nlayers; i++)
    {
        const grad_layer_t *prev = &gradient.layers[i-1];
        gradient.layers[i] = (grad_layer_t) {
            .dcdw = (mat_t) {
                .memory = &prev->dcdw.memory[prev->dcdw.cols * prev->dcdw.rows],
                .rows = network->layers[i].weights.rows,
                .cols = network->layers[i].weights.cols,
            },
            .dcdz = (mat_t) {
                .memory = &prev->dcdz.memory[prev->dcdz.cols * prev->dcdz.rows],
                .rows = network->layers[i].weights.rows,
                .cols = network->layers[i].weights.cols,
            }
        };
    }
    return gradient;
}

typedef struct {
    layer_t shallow;
    layer_t middle;
    layer_t deep;
    grad_layer_t grad_deep;
} grad_window_t;

static void compute_grad_layer (grad_layer_t *middle_gradient, const grad_window_t *window)
{
    const unsigned int rows = window->middle.weights.rows;
    float *jacobian_memory = malloc(sizeof(float) * rows * rows);
    assert(jacobian_memory);
    mat_t jacobian = (mat_t) {
        .memory = jacobian_memory,
        .rows = rows,
        .cols = rows,
    };

    window->middle.prime(window->middle, &jacobian);
    float *dcda_memory = malloc(sizeof(float) * rows);

    mat_t dcda = (mat_t) {
        .memory = dcda_memory,
        .rows = rows,
        .cols = rows,
    };

    mat_transpose_mul_mat (&window->deep.weights, &window->grad_deep.dcdz, &dcda);
    mat_mul_mat (&jacobian, &dcda, &middle_gradient->dcdz);
    mat_mul_mat_transpose (&window->shallow.activations, &middle_gradient->dcdz, &middle_gradient->dcdw);

    free(dcda.memory);
    free(jacobian.memory);
}

void backward(grad_network_t *gradient, const network_t *network, const mat_t *targets)
{
    layer_t *last_layer = &network->layers[network->nlayers - 1];
    grad_layer_t *last_gradient_layer = &gradient->layers[gradient->nlayers - 1];
    layer_t *second_to_last_layer = &network->layers[network->nlayers - 2];

    float *jacobian_memory = calloc(last_layer->activations.rows * last_layer->activations.rows, sizeof(float));
    mat_t jacobian = {
        .memory = jacobian_memory,
        .rows = last_layer->activations.rows,
        .cols = last_layer->activations.cols,
    };

    last_layer->prime(last_layer, jacobian);

    memset(last_gradient_layer->dcdz, 0, last_layer->activations.rows * sizeof(float));

    for (unsigned int i = 0; i < last_layer->activations.rows; i++)
    {

        float a = last_layer->activations[i];
        float n = (float)last_layer->rows;
        //HARD CODED FOR MSE
        float dcda = 2*(a - targets->memory[i])/n;

        for (unsigned int j = 0; j < last_layer->activations.rows; j++)
        {
            last_gradient_layer->dcdz[j] += jacobian[i*last_layer->rows + j] * dcda;
        }
    }


    mat_mul_mat_transpose (&second_to_last_layer->activations, &last_gradient_layer->dcdz, &last_gradient_layer->dcdw);

    free(jacobian.memory);

    for (unsigned int i = gradient->nlayers - 1; i >= 1; i--)
    {
        grad_window_t window = {
            .shallow = network.layers[i-1],
            .middle = network.layers[i],
            .deep = network.layers[i+1],
            .gradient_deep = gradient->layers[i+1]
        };

        compute_grad_layer(&gradient->layers[i-1], &window);
    }
}

void grad_descent(network_t *network, const grad_network_t *gradient)
{
    for (unsigned int i = 1; i < network->nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const grad_layer_t *grad = &gradient->layers[i-1];
        const unsigned int rows = layer->weights.rows;
        const unsigned int cols = layer->weights.cols;
        const float learning_rate = 0.1;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                layer->weights.memory[cols * j + k] -= grad->dcdw.memory[cols * j + k] * learning_rate;
            }
        }
    }
}

void destroy_grad(grad_network_t *gradient)
{
    free(gradient->layers->dcdw.memory);
    free(gradient->layers->dcdz.memory);
    free(gradient->layers);
}

void print_activations(const network_t *network)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->activations.rows;

        printf("layer %d:\n\n\t",i);
        for (unsigned int j = 0; j < rows; j++)
        {
            printf(" %.2f ", &layer->activations[ j * &layer->activations.cols +  0]);
        }
        printf("\n\n");
    }
}

void print_grad(const grad_network_t *gradient)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < gradient->nlayers; i++)
    {
        grad_layer_t *layer = &gradient->layers[i];
        const unsigned int rows = layer->dcdw.rows;
        const unsigned int cols = layer->dcdw.cols;

        printf("layer %d-%d:\n\n", i, i+1);
        for (unsigned int j = 0; j < rows; j++)
        {
            printf("\t|");
            for (unsigned int k = 0; k < cols; k++)
            {
                printf("%0.3f ", &layer->dcdw[ j * &layer->dcdw.cols +  k]);
            }
            printf("\t|\n");
        }
    }
}

void print_weights(const network_t *network)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->weights.rows;
        const unsigned int cols = layer->weights.cols;

        printf("layer %d-%d:\n\n", i, i+1);
        for (unsigned int j = 0; j < rows; j++)
        {
            printf("\t|");
            for (unsigned int k = 0; k < cols; k++)
            {
                printf("%0.3f ", &layer->weights[ j * &layer->weights.cols +  k]);
            }
            printf("\t|\n");
        }
    }
}
