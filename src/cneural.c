#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cneural.h"

float random() 
{
    return (float)rand() / RAND_MAX;
}

//ACTIVATIONS

void sigma_activation (layer_t *layer) 
{
    for (unsigned int i = 0; i < layer->rows; i++)
    {
        layer->activations[i] = 1 / (1 + exp(-layer->activations[i]));
    }
}


void relu_activation (layer_t *layer) 
{
    for (unsigned int i = 0; i < layer->rows; i++)
    {
        layer->activations[i] =MAX(layer->activations[i], 0);
    }
}


void softmax_activation (layer_t *layer)
{
    float sum = 0;
    for (unsigned int i = 0; i < layer->rows; i++)
    {
        sum += exp(layer->activations[i]);
    }
    for (unsigned int i = 0; i < layer->rows; i++)
    {
        layer->activations[i] = exp(layer->activations[i]) / sum;
    }
}


//DERIVATIVES

void sigma_prime(const layer_t *layer, mat_t *jacobian)
{
    const unsigned int rows = jacobian.rows
    const unsigned int cols = jacobian.cols;
    float *m = jacobian->memory;
    memset(m, 0, sizeof(*m) * rows * cols);

    assert(
            (rows == layer->activations.len) &&
            (cols == layer->activations.len) &&
            "incompatible jacobian dimensions for layer"
    )

    for (unsigned int i = 0; i < rows; i++)
    {
        float a = layer.activations[i];
        m[i * cols + i] = a * (1 - a);
    }
}


void softmax_prime(const layer_t *l, mat_t *jacobian)
{
    const unsigned int rows = jacobian.rows;
    const unsigned int cols = jacobian.cols;

    assert(
            (rows == layer->activations.len) &&
            (cols == layer->activations.len) &&
            "incompatible jacobian dimensions for layer"
    )


    for (unsigned int i = 0; i < rows; i++)
    {
            float si = layer.activations[i];
            float sj = layer.activations[j];

            if (i == j) 
            {
                mat_at(jacobian, i ,j) = si * (1 - si);
            }

            else 
            {
                mat_at(jacobian, i ,j) = -si*sj;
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
    )

    float total_err = 0;
    for (unsigned int i = 0; i < rows; i++)
    {
        for (unsigned int j = 0; j < cols; j++)
        {
            const float diff = mat_at(targets, i, j) - mat_at(targets, i, j);
            total_err += diff * diff;
        }
    }
    return total_err/(rows*cols);
}

network_t create_network(const network_structure_t *structure) 
{
    assert(structure->nlayers >= 2 && "need structure to have length >= 2, for in out layers");
    unsigned int weight_memory_len = structure->layer_nodes[0];

    for (unsigned int i = 1; i < len; i++)
    {
        const unsigned int prev = weight_memory_len;
        weight_memory_len += structure[i] * structure[i-1];
        assert(prev <= weight_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < weight_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int activations_memory_len = 0;
    for (unsigned int i = 0; i < len; i++)
    {
        const unsigned int prev = activations_memory_len;
        activations_memory_len += structure[i];
        assert(prev <= activations_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < activations_memory_len && "cannot have a 0 node layer, does not make sense");

    }

    float *weight_memory = malloc(sizeof (float) * weight_memory_len);
    float *activation_memory = malloc(sizeof(float) * activations_memory_len);
    float *pre_activation_memory = malloc(sizeof(float) * activations_memory_len);
    layer_t *layer_memory = malloc(sizeof(layer_t) * len);

    assert(weight_memory);
    assert(activation_memory);
    assert(pre_activation_memory);
    assert(layer_memory);

    network_t network =  {
        .layers = layer_memory,
        .nlayers = structure->nlayers,
        .loss_function = structure->loss_function;

    };

    layer_t input = (layer_t) { 
        .weights = (mat_t){
            .memory = &weight_memory[0], 
            .rows = structure->layer_nodes[0],
            .cols = 1
        },
        .activations = (mat_t){
            .memory = &activation_memory[0],
            .rows = structure->layer_nodes[0],
            .cols = 1
        },
        .pre_activations = (mat_t){
            .memory = &activation_memory[0],
            .rows = structure->layer_nodes[0],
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
                .memory = &weight_memory[prev->weights.rows * prev-weights.cols], 
                .rows = structure->layer_nodes[i],
                .cols = prev->weights.rows,
            },
            .activations = (mat_t){
                .memory = &activation_memory[prev->activations.rows * prev->activations.cols], 
                .rows = structure->layer_nodes[i],
                .cols = 1
            },
            .pre_activations = (mat_t){
                .memory = &pre_activation_memory[prev->pre_activations.rows * prev->pre_activations.cols], 
                .rows = structure->layer_nodes[i],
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

void one_initialize_weights (network_t *network) 
{
    const unsigned int nlayers = network->nlayers;
    for (unsigned int i = 0; i < nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->rows;
        const unsigned int cols = layer->cols;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                layer->weights[j*cols + k] = 1.0f;
            }
        }
    }
}

void random_initialize_weights (network_t *network)
{
    const unsigned int nlayers = network->nlayers;
    for (unsigned int i = 0; i < nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->rows;
        const unsigned int cols = layer->cols;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                layer->weights[j*cols + k] = random();
            }
        }
    }
}

void forward(network_t *network, const mat_t *data, const mat_t *targets) 
{
    layer_t *input = &network->layers[0];
    assert(input->cols == 1 && "unexpected thickness from the input layer, max cols == 1");
    assert(data->cols == 1 && "this function is only meant to handle 1 training example at a time");

    mat_assign_mat(input->activations, data);
    mat_assign_mat(input->pre_activations, data);

    for (unsigned int i = 1; i < network->len; i++)
    {
        layer_t *out_layer = &network->layers[i];
        const layer_t *in_layer =  &network->layers[i-1];

        mat_mul(out_layer->weights, in_layer->activations, out_layer->activations);
        mat_assign_mat(out_layer->pre_activations, out_layer->activations);
        out_layer.activate(&out_layer);
        out_layer.activate(&out_layer);
    }

    layer_t *output = &network->layers[network->nlayers - 1];
    network->loss = network->loss_function(output->activations, targets);
}

grad_network_t create_grad_network(const network_t *network) 
{
    assert(network.len >= 2 && "should have separate input and output layers at least");

    unsigned int dcdw_memory_len = 0;
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        const unsigned int prev = dcdw_memory_len;
        const layer_t *layer = network->layers[i];
        dcdw_memory_len += layer.rows * layer.cols; 
        assert(prev <= dcdw_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < dcdw_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int dcdz_memory_len = 0;
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        const unsigned int prev = dcdz_memory_len;
        const layer_t *layer = network->layers[i];
        dcdz_memory_len += layer.rows; 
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
        .len = network->nlayers
        };

    grad_layer_t input = (grad_layer_t) { 
        .dcdw = (mat_t){
            .memory = dcdw_memory,
            .rows = network.layers[0].rows,
            .cols = network.layers[0].cols,
        },
        .dcdw = (mat_t){
            .memory = dcdz_memory,
            .rows = network.layers[0].rows,
            .cols = network.layers[0].cols,
        }
    };

    gradient.layers[0] = input;

    for (unsigned int i = 1; i < gradient.len; i++)
    {
        const grad_layer_t *prev = &gradient.layers[i-1];
        gradient.layers[i] = (grad_layer_t) {
            .dcdw = (mat_t) {
                .memory = &prev.dcdw[prev->dcdw.cols * prev->dcdw.rows],
                .rows = network->layers[i].weights.rows,
                .cols = network->layers[i].weights.cols,
            },
            .dcdz = (mat_t) {
                .memory = &prev.dcdz[prev->dcdz.cols * prev->dcdz.rows],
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

static void compute_grad_layer (grad_layer_t *middle_gradient, const gradient_window *window)
{
    const unsigned int rows = window.middle.rows;
    float *jacobian = calloc(rows * rows, sizeof(float));
    window.middle.prime(window.middle, jacobian);
    float *dcda = malloc(sizeof(float) * rows);

    mat_transpose_mul_mat (window.deep.weights, window.gradient_deep.dcdz, dcda);
    mat_mul_mat (jacobian, dcda ,middle_gradient->dcdz);
    mat_mul_mat (jacobian, dcda ,middle_gradient->dcdw);


    for (unsigned int i = 0; i < rows; i++) {
        for (unsigned int j = 0; j < window.middle.cols; j++) {
            float input = window.shallow.activations[j];
            middle_gradient->dcdw[i * window.middle.cols + j] = input * middle_gradient->dcdz[i];
        }
    }

    free(dcda);
    free(jacobian);
}

void backward(grad_network *gradient, network network, float *y)
{
    layer_t last_layer = network.layers[network.len - 1];
    layer_t second_to_last_layer = network.layers[network.len - 2];
    grad_layer_t last_gradient_layer = gradient->layers[gradient->len-1];

    float *jacobian = calloc(last_layer.rows * last_layer.rows, sizeof(float));

    last_layer.prime(last_layer, jacobian);

    memset(last_gradient_layer.dcdz, 0, last_layer.rows * sizeof(float));

    for (unsigned int i = 0; i < last_layer.rows; i++)
    {

        float a = last_layer.activations[i];
        float n = (float)last_layer.rows;
        float dcda = 2*(a - y[i])/n;

        for (unsigned int j = 0; j < last_layer.rows; j++)
        {
            last_gradient_layer.dcdz[j] += jacobian[i*last_layer.rows + j] * dcda;
        }
    }


    for (unsigned int i = 0; i < last_layer.rows; i++)
    {
        for (unsigned int j = 0; j < last_layer.cols; j++)
        {
            float aj = second_to_last_layer.activations[j];
            last_gradient_layer.dcdw[i*last_layer.cols + j] = aj * last_gradient_layer.dcdz[i];
        }
    }

    free(jacobian);

    for (unsigned int i = gradient->len-1; i >= 1; i--)
    {
        gradient_window window = {
            .shallow = network.layers[i-1],
            .middle = network.layers[i],
            .deep = network.layers[i+1],
            .gradient_deep = gradient->layers[i]
        };

        compute_grad_layer(&gradient->layers[i-1], window);
    }
}


void grad_descent(network_t *network, const grad_network_t gradient)
{
    for (unsigned int i = 1; i < network->len; i++)
    {
        layer_t layer = network->layers[i];
        grad_layer_t grad = gradient.layers[i-1];
        const unsigned int rows = layer.rows;
        const unsigned int cols = layer.cols;
        const float learning_rate = 0.1;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                network->layers[i].weights[cols * j + k] -= grad.dcdw[cols * j + k] * learning_rate;
            }
        }
    }
}


void destroy_grad(grad_network_t gradient)
{
    const grad_layer_t *layer = &gradient.layers[0];
    free(layer->dcdw);
    free(layer->dcdz);
    free(gradient.layers);
}


void print_activations(network_t network)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < network.len; i++)
    {
        layer_t layer = network.layers[i];
        printf("layer %d:\n\n\t",i);
        for (unsigned int j = 0; j < layer.rows; j++)
        {
            printf(" %.2f ", layer.activations[j]);
        }
        printf("\n\n");
    }
}

void print_grad(grad_network_t gradient)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < gradient.len; i++)
    {
        grad_layer_t layer = gradient.layers[i];
        printf("layer %d-%d:\n\n", i, i+1);
        for (unsigned int j = 0; j < layer.rows; j++)
        {
            printf("\t|");
            for (unsigned int k = 0; k < layer.cols; k++)
            {
                printf("%0.3f ", layer.dcdw[j*layer.cols + k]);
            }
            printf("\t|\n");
        }
    }
}

void print_weights(network_t network)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < network.len; i++)
    {
        layer_t layer = network.layers[i];
        printf("layer %d-%d:\n\n", i, i+1);
        for (unsigned int j = 0; j < layer.rows; j++)
        {
            printf("\t|");
            for (unsigned int k = 0; k < layer.cols; k++)
            {
                printf("%0.3f ", layer.weights[j*layer.cols + k]);
            }
            printf("\t|\n");
        }
    }
}

static inline float *mat_at (mat_t *mat, const unsigned int row, const unsigned int col){
    assert(row < mat->rows);
    assert(col < mat->cols);
    return mat->memory[mat->cols * row + col];
}

static void mat_mul_mat(const mat_t *left, const mat_t *right, mat_t *out)
{
    const unsigned int rows = left->rows;
    const unsigned int cols = right->cols;

    assert(right->rows == left->cols);
    memset(output, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            for (unsigned int k = 0; k < right->rows; k++) 
            {
                *mat_at(out, i, j) += *mat_at(left, i, k) * mat_at(right, k, j);
            }
        }
    }
}

static void mat_mul_mat_transpose (const mat_t *left, const mat_t *right, mat_t *out)
{
    const unsigned int rows = left->rows;
    const unsigned int cols = right->cols;

    assert(right->rows == left->cols);
    memset(output, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            for (unsigned int k = 0; k < right->rows; k++) 
            {
                *mat_at(out, i, j) += *mat_at(left, k, i) * mat_at(right, k, j);
            }
        }
    }
}

static void mat_transpose_mul_mat (const mat_t *left, const mat_t *right, mat_t *out) 
{
    const unsigned int rows = left->rows;
    const unsigned int cols = right->cols;

    assert(right->rows == left->cols);
    memset(output, 0, sizeof(float) * cols * rows);

    for (unsigned int i = 0; i < rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            for (unsigned int k = 0; k < right->rows; k++) 
            {
                *mat_at(out, i, j) += *mat_at(left, i, k) * mat_at(right, j, k);
            }
        }
    }
}

static void mat_add_scalar(mat_t *mat, float scalar)
{
    const unsigned int rows = mat->rows;
    const unsigned int cols = mat->cols;

    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            *mat_at(mat, i, j) += scalar;
        }
    }
}

static void scalar_sub_mat(float scalar, mat_t *mat)
{
    const unsigned int rows = mat->rows;
    const unsigned int cols = mat->cols;

    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            *mat_at(mat, i, j) = scalar - *mat_at(mat, i, j);
        }
    }
}

static void mat_mul_scalar (float scalar, mat_t *mat)
{
    const unsigned int rows = mat->rows;
    const unsigned int cols = mat->cols;

    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < cols; j++) 
        {
            *mat_at(mat, i, j) *= scalar;
        }
    }
}

static void mat_assign_mat (mat_t *dst, const mat_t src){
    assert (dst->rows == src->rows && "trying to assign matrices of incompatible dimensions");
    assert (dst->cols == src->cols && "trying to assign matrices of incompatible dimensions");
    for (unsigned int i = 0; i < mat->rows; i++) 
    {
        for (unsigned int j = 0; j < mat->cols; j++) 
        {
            *mat_at(dst, i, j) = *mat_at(src, i, j);
        }
    }
}

#endif //NEURALNET 
