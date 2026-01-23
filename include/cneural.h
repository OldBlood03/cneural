#ifndef CNEURAL
#define CNEURAL
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define MAX(x,y) ((x) > (y) ? (x) : (y))

typedef struct gradient_layer_t{
    float *dcdw;
    float *dcdz;
    unsigned int rows;
    unsigned int cols;
} gradient_layer_t;

typedef struct gradient_network_t{
    gradient_layer_t *layers;
    unsigned int len;
} gradient_network_t;

typedef struct layer_t{
    float *weights;
    unsigned int rows;
    unsigned int cols;
    float *activations;
    float *pre_activations;

    void (*activate)(struct layer_t*);
    void (*prime)(const struct layer_t, float *jacobian);
} layer_t;

typedef struct network_t{
    layer_t *layers;
    unsigned int len;
} network_t;

typedef struct gradient_window{
    layer_t shallow;
    layer_t middle;
    layer_t deep;
    gradient_layer_t gradient_deep;
} gradient_window;

typedef enum network_init_mode {
    RANDOM,
    ONE,
} network_init_mode;


float Random();

//ACTIVATIONS
void SigmoidActivation (layer_t *layer);
void ReluActivation    (layer_t *layer);
void SoftmaxActivation (layer_t *layer);

//DERIVATIVES
void SigmoidPrime(const layer_t layer, float *jacobian);
void SoftmaxPrime(const layer_t layer, float *jacobian);

//LOSS FUNCTIONS
float MSE(const float *yhat, const float *y, unsigned int len);

network_t CreateNetwork(const unsigned int *structure, unsigned int len);
void DestroyNetwork (network_t network);
void InitWeights (network_t *network, network_init_mode mode);
void ForwardPass(network_t *network, const float *data);

//GRADIENT MANIPULATION
gradient_network_t CreateGradientNetwork(network_t network);
void ComputeGradientLayer (gradient_layer_t* middle_gradient, gradient_window window);
void BackPass(gradient_network_t *gradient, network_t network, float *y);
void GradientDescent(network_t *network, const gradient_network_t gradient);
void DestroyGradient(gradient_network_t gradient);

void PrintActivations(network_t network);
void PrintGradient(gradient_network_t gradient);
void PrintWeights(network_t network);
#endif //CNEURAL 

#ifdef CNEURAL_IMPLEMENTATION
float Random() 
{
    return (float)rand() / RAND_MAX;
}

//ACTIVATIONS

void SigmoidActivation (layer_t *layer) 
{
    for (unsigned int i = 0; i < layer->rows; i++)
    {
        layer->activations[i] = 1 / (1 + exp(-layer->activations[i]));
    }
}

void ReluActivation (layer_t *layer) 
{
    for (unsigned int i = 0; i < layer->rows; i++)
    {
        layer->activations[i] =MAX(layer->activations[i], 0);
    }
}

void SoftmaxActivation (layer_t *layer)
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

void SigmoidPrime(const layer_t layer, float *jacobian)
{
    for (unsigned int i = 0; i < layer.rows; i++)
    {
        float a = layer.activations[i];
        jacobian[i * layer.rows + i] = a * (1 - a);
    }
}


void SoftmaxPrime(const layer_t layer, float *jacobian)
{
    const unsigned int rows = layer.rows;
    const unsigned int cols = layer.rows;
    for (unsigned int i = 0; i < rows; i++)
    {
        for (unsigned int j = 0; j < cols; j++)
        {
            float si = layer.activations[i];
            float sj = layer.activations[j];
            if (i == j) 
            {
                jacobian[i * cols + j] = si * (1 - si);
            }
            else 
            {
                jacobian[i * cols + j] = -si*sj;
            }
        }
    }
}

//LOSS FUNCTIONS

float MSE(const float *yhat, const float *y, unsigned int len) 
{
    float mse = 0;
    for (unsigned int i = 0; i < len; i++)
    {
        mse += (y[i]-yhat[i])*(y[i]-yhat[i]);
    }
    return mse/len;
}

network_t CreateNetwork(const unsigned int *structure, unsigned int len) 
{
    assert(len >= 2 && "need structure to have length >= 2, for in out layers");

    unsigned int weight_memory_len = structure[0];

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

    layer_t input = (layer_t) { 
        .weights = &weight_memory[0], 
        .rows = structure[0],
        .cols = 1,
        .activations = &activation_memory[0],
        .pre_activations = &pre_activation_memory[0],

        .activate = SigmoidActivation,
        .prime = SigmoidPrime
    };

    layer_memory[0] = input;

    for (unsigned int i = 1; i < len; i++)
    {
        const layer_t *prev = &layer_memory[i-1];

        if (i == len - 1)
        {
            layer_memory[i] = (layer_t) {
                .weights = &prev->weights[prev->rows*prev->cols],
                .rows = structure[i],
                .cols = prev->rows,
                .activations = &prev->activations[prev->rows],
                .pre_activations = &prev->pre_activations[prev->rows],
                .activate = SoftmaxActivation,
                .prime = SoftmaxPrime
            };
        } 
        else
        {
            layer_memory[i] = (layer_t) {
                .weights = &prev->weights[prev->rows*prev->cols],
                .rows = structure[i],
                .cols = prev->rows,
                .activations = &prev->activations[prev->rows],
                .pre_activations = &prev->pre_activations[prev->rows],
                .activate = SigmoidActivation,
                .prime = SigmoidPrime
            };
        }
    }

    return (network_t) {
        .layers = layer_memory,
        .len = len,
    };
}

void DestroyNetwork (network_t network)
{
    free(network.layers->pre_activations);
    free(network.layers->activations);
    free(network.layers->weights);
    free(network.layers);
}

void OneInitializeWeights (network_t *network) 
{
    const unsigned int len = network->len;
    for (unsigned int i = 0; i < len; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->rows;
        const unsigned int cols = layer->cols;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                layer->weights[j*cols + k] = Random() - 0.5;
            }
        }
    }
}

void ForwardPass(network_t *network, const float *data) 
{
    layer_t *input = &network->layers[0];
    assert(input->cols == 1 && "unexpected thickness from the input layer, max cols == 1");

    for (unsigned int i = 0; i < input->rows; i++)
    {
            input->activations[i] = data[i];
            input->pre_activations[i] = data[i];
    }

    for (unsigned int i = 1; i < network->len; i++)
    {

        layer_t out_layer = network->layers[i];
        layer_t in_layer = network->layers[i-1];

        float *left = out_layer.weights;
        const unsigned int lrows = out_layer.rows;
        const unsigned int lcols = out_layer.cols;

        float *right = in_layer.activations;
        const unsigned int rrows = in_layer.rows;
        const unsigned int rcols = 1;

        float *out = out_layer.activations;

        for (unsigned int i = 0; i < lrows; i++) 
        {
            for (unsigned int j = 0; j < rcols; j++) 
            {
                for (unsigned int k = 0; k < rrows; k++) 
                {
                    out[i * rcols + j] += left[i * lcols + k] * right[k * rcols + j];
                }
            }
        }

        memcpy (out_layer.pre_activations, out_layer.activations, out_layer.rows * sizeof(float));

        if (i < network->len-1)
        {
            out_layer.activate(&out_layer);
        }
        else 
        {
            out_layer.activate(&out_layer);
        }
    }
}

gradient_network_t CreateGradientNetwork(network_t network) 
{
    assert(network.len >= 2 && "should have separate input and output layers at least");
    unsigned int dcdw_memory_len = 0;

    for (unsigned int i = 1; i < network.len; i++)
    {
        const unsigned int prev = dcdw_memory_len;
        layer_t layer = network.layers[i];
        dcdw_memory_len += layer.rows * layer.cols; 
        assert(prev <= dcdw_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < dcdw_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int dcdz_memory_len = 0;

    for (unsigned int i = 1; i < network.len; i++)
    {
        const unsigned int prev = dcdz_memory_len;
        layer_t layer = network.layers[i];
        dcdz_memory_len += layer.rows; 
        assert(prev <= dcdz_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < dcdz_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    float *dcdw_memory = malloc(sizeof(float) * dcdw_memory_len);
    float *dcdz_memory = malloc(sizeof(float) * dcdz_memory_len);
    gradient_layer_t *layer_memory = malloc(sizeof(gradient_layer_t) * network.len);

    assert(dcdw_memory);
    assert(dcdz_memory);
    assert(layer_memory);

    gradient_network_t gradient = {
        .layers = layer_memory,
        .len = network.len - 1
        };

    gradient_layer_t first_weighted_layer = (gradient_layer_t) { 
        .dcdw = dcdw_memory,
        .dcdz = dcdz_memory,
        .rows = network.layers[1].rows,
        .cols = network.layers[1].cols,
    };

    gradient.layers[0] = first_weighted_layer;

    for (unsigned int i = 1; i < gradient.len; i++)
    {
        const gradient_layer_t prev = gradient.layers[i-1];
        gradient.layers[i] = (gradient_layer_t) {
            .dcdw = &prev.dcdw[prev.cols * prev.rows],
            .dcdz = &prev.dcdz[prev.rows],
            .rows = network.layers[i+1].rows,
            .cols = network.layers[i+1].cols,
        };
    }
    return gradient;
}

void ComputeGradientLayer (gradient_layer_t* middle_gradient, gradient_window window)
{
    const unsigned int rows = window.middle.rows;
    float *jacobian = calloc(rows * rows, sizeof(float));
    window.middle.prime(window.middle, jacobian);
    float *dcda = malloc(sizeof(float) * rows);

    for (unsigned int i = 0; i < rows; i++) {
        dcda[i] = 0;
        for (unsigned int k = 0; k < window.deep.rows; k++) {
            float weight = window.deep.weights[k * window.deep.cols + i];
            float delta_next = window.gradient_deep.dcdz[k];

            dcda[i] += weight * delta_next;
        }
    }

    for (unsigned int j = 0; j < rows; j++) {
        middle_gradient->dcdz[j] = 0;
        for (unsigned int i = 0; i < rows; i++) {
            float derivative = jacobian[i * rows + j];
            middle_gradient->dcdz[j] += derivative * dcda[i];
        }
    }

    for (unsigned int i = 0; i < rows; i++) {
        for (unsigned int j = 0; j < window.middle.cols; j++) {
            float input = window.shallow.activations[j];
            middle_gradient->dcdw[i * window.middle.cols + j] = input * middle_gradient->dcdz[i];
        }
    }

    free(dcda);
    free(jacobian);
}

void BackPass(gradient_network_t *gradient, network_t network, float *y)
{
    layer_t last_layer = network.layers[network.len - 1];
    layer_t second_to_last_layer = network.layers[network.len - 2];
    gradient_layer_t last_gradient_layer = gradient->layers[gradient->len-1];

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
        ComputeGradientLayer(&gradient->layers[i-1], window);
    }
}


void GradientDescent(network_t *network, const gradient_network_t gradient) {
    for (unsigned int i = 1; i < network->len; i++)
    {
        layer_t layer = network->layers[i];
        gradient_layer_t grad = gradient.layers[i-1];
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

void DestroyGradient(gradient_network_t gradient)
{
    const gradient_layer_t *layer = &gradient.layers[0];
    free(layer->dcdw);
    free(layer->dcdz);
    free(gradient.layers);
}

void PrintActivations(network_t network)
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

void PrintGradient(gradient_network_t gradient)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < gradient.len; i++)
    {
        gradient_layer_t layer = gradient.layers[i];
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

void PrintWeights(network_t network)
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
#endif //CNEURAL_IMPLEMENTATION
