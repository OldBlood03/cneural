#ifndef CNEURAL
#define CNEURAL
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define MAX(x,y) ((x) > (y) ? (x) : (y))

typedef struct layer_t{
    float *weights;
    float *activations;
    float *pre_activations;
    float *dcdw;
    float *dcdz;

    unsigned int rows;
    unsigned int cols;

    void (*activate)(struct layer_t*);
    void (*differentiate)(const struct layer_t, float *jacobian);
} layer_t;

typedef void (*activation_ft)(layer_t*);
typedef void (*derivative_ft)(const layer_t, float *jacobian);
typedef float (*loss_ft)(const float *yhat, const float *y, unsigned int len);
typedef void (*loss_derivative_ft)(const float *y, const float *yhat, unsigned int len, float *dcda);

typedef struct network_structure_t{
    unsigned int *layer_node_counts;
    unsigned int nlayers;
    activation_ft *activation_functions;
    derivative_ft *derivative_functions;

    loss_ft loss_function;
    loss_derivative_ft loss_derivative_function;
} network_structure_t;

typedef struct network_t{
    layer_t *layers;
    loss_ft loss_function;
    loss_derivative_ft loss_derivative_function;
    unsigned int nlayers;
} network_t;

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
void SigmoidDerivative(const layer_t layer, float *jacobian);
void SoftmaxDerivative(const layer_t layer, float *jacobian);

//LOSS FUNCTIONS
float MSELoss(const float *yhat, const float *y, unsigned int len);
float CrossEntropyLoss(const float *yhat, const float *y, unsigned int len);

//LOSS FUNCTION DERIVATIVES
void MSEDerivative(const float *yhat, const float *y, unsigned int len, float *dcda);
void CrossEntropyDerivative(const float *yhat, const float *y, unsigned int len, float *dcda);

network_t CreateNetwork(network_structure_t structure);
void DestroyNetwork (network_t network);
void InitWeights (network_t *network, network_init_mode mode);
void ForwardPass(network_t *network, const float *data);

//GRADIENT MANIPULATION
void BackPass(network_t *network, float *targets);
void GradientDescent(network_t *network, float learning_rate);

void PrintActivations(network_t network);
void PrintGradient(network_t gradient);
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

void SigmoidDerivative(const layer_t layer, float *jacobian)
{
    memset(jacobian, 0, layer.rows * layer.rows * sizeof(float));
    for (unsigned int i = 0; i < layer.rows; i++)
    {
        float a = layer.activations[i];
        jacobian[i * layer.rows + i] = a * (1 - a);
    }
}


void SoftmaxDerivative(const layer_t layer, float *jacobian)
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

float MSELoss(const float *yhat, const float *y, unsigned int len) 
{
    float mse = 0;
    for (unsigned int i = 0; i < len; i++)
    {
        mse += (y[i]-yhat[i])*(y[i]-yhat[i]);
    }
    return mse/len;
}

void MSEDerivative(const float *yhat, const float *y, unsigned int len, float *dcda){
    for (unsigned int i = 0; i < len; i++){
        float a = yhat[i];
        float n = len;
        dcda[i] = 2*(a - y[i])/n;
    }
}

network_t CreateNetwork(network_structure_t structure) 
{
    assert(structure.nlayers >= 2 && "need structure to have length >= 2, for in out layers");

    unsigned int weight_memory_len = structure.layer_node_counts[0];

    for (unsigned int i = 1; i < structure.nlayers; i++)
    {
        const unsigned int prev = weight_memory_len;
        weight_memory_len += structure.layer_node_counts[i] * structure.layer_node_counts[i-1];
        assert(prev <= weight_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < weight_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    unsigned int activations_memory_len = 0;

    for (unsigned int i = 0; i < structure.nlayers; i++)
    {
        const unsigned int prev = activations_memory_len;
        activations_memory_len += structure.layer_node_counts[i];
        assert(prev <= activations_memory_len && "uint rollover detected, this application was not meant to handle this size networks");
        assert(prev < activations_memory_len && "cannot have a 0 node layer, does not make sense");
    }

    float *weight_memory = malloc(sizeof (float) * weight_memory_len);
    float *dcdw_memory = malloc(sizeof (float) * weight_memory_len);
    float *activation_memory = malloc(sizeof(float) * activations_memory_len);
    float *pre_activation_memory = malloc(sizeof(float) * activations_memory_len);
    float *dcdz_memory = malloc(sizeof(float) * activations_memory_len);
    layer_t *layer_memory = malloc(sizeof(layer_t) * structure.nlayers);

    assert(weight_memory);
    assert(dcdw_memory);
    assert(activation_memory);
    assert(pre_activation_memory);
    assert(dcdz_memory);
    assert(layer_memory);

    network_t network = {
        .layers = layer_memory,
        .nlayers = structure.nlayers,
        .loss_function = structure.loss_function,
        .loss_derivative_function = structure.loss_derivative_function,
    };

    layer_t input = (layer_t) { 
        .weights = &weight_memory[0], 
        .dcdw = &dcdw_memory[0],
        .rows = structure.layer_node_counts[0],
        .cols = 1,
        .activations = &activation_memory[0],
        .pre_activations = &pre_activation_memory[0],
        .dcdz = &dcdz_memory[0],

        .activate = structure.activation_functions[0],
        .differentiate = structure.derivative_functions[0]
    };

    layer_memory[0] = input;

    for (unsigned int i = 1; i < structure.nlayers; i++)
    {

        const layer_t *prev = &network.layers[i-1];

        network.layers[i] = (layer_t) {
            .weights = &prev->weights[prev->rows*prev->cols],
            .dcdw = &dcdw_memory[prev->rows*prev->cols],
            .rows = structure.layer_node_counts[i],
            .cols = prev->rows,
            .activations = &prev->activations[prev->rows],
            .pre_activations = &prev->pre_activations[prev->rows],
            .dcdz = &dcdz_memory[prev->rows],

            .activate = structure.activation_functions[i],
            .differentiate = structure.derivative_functions[i],
        };
    }

    return network;
}

void DestroyNetwork (network_t network)
{
    free(network.layers->pre_activations);
    free(network.layers->activations);
    free(network.layers->weights);
    free(network.layers->dcdw);
    free(network.layers->dcdz);
    free(network.layers);
}

void InitializeWeights (network_t *network, network_init_mode mode) 
{
    for (unsigned int i = 0; i < network->nlayers; i++)
    {
        layer_t *layer = &network->layers[i];
        const unsigned int rows = layer->rows;
        const unsigned int cols = layer->cols;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                switch (mode){
                    case ONE:
                        layer->weights[j*cols + k] = 1.0f;
                        break;
                    case RANDOM:
                        layer->weights[j*cols + k] = Random() - 0.5;
                        break;
                }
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

    for (unsigned int i = 1; i < network->nlayers; i++)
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
        memset(out, 0, lrows * sizeof(float));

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
        out_layer.activate(&out_layer);
    }
}

static void ComputeGradientLayer (const layer_t shallow, layer_t *middle, const layer_t deep)
{
    const unsigned int rows = middle->rows;
    float *jacobian = malloc(sizeof(float) * rows * rows);
    middle->differentiate(*middle, jacobian);
    float *dcda = malloc(sizeof(float) * rows);

    for (unsigned int i = 0; i < rows; i++) {
        dcda[i] = 0;
        for (unsigned int k = 0; k < deep.rows; k++) {
            float weight = deep.weights[k * deep.cols + i];
            float delta_next = deep.dcdz[k];
            dcda[i] += weight * delta_next;
        }
    }

    for (unsigned int j = 0; j < rows; j++) {
        middle->dcdz[j] = 0;
        for (unsigned int i = 0; i < rows; i++) {
            float derivative = jacobian[i * rows + j];
            middle->dcdz[j] += derivative * dcda[i];
        }
    }

    for (unsigned int i = 0; i < rows; i++) {
        for (unsigned int j = 0; j < middle->cols; j++) {
            float input = shallow.activations[j];
            middle->dcdw[i * middle->cols + j] = input * middle->dcdz[i];
        }
    }

    free(dcda);
    free(jacobian);
}

void BackPass(network_t *network, float *targets)
{
    layer_t last_layer = network->layers[network->nlayers - 1];
    layer_t second_to_last_layer = network->layers[network->nlayers - 2];

    float *jacobian = malloc(sizeof(float) * last_layer.rows * last_layer.rows);
    float *dcda = malloc(sizeof(float) * last_layer.rows);
    last_layer.differentiate(last_layer, jacobian);
    memset(last_layer.dcdz, 0, last_layer.rows * sizeof(float));

    assert(dcda);
    assert(jacobian);

    MSEDerivative(last_layer.activations, targets, last_layer.rows, dcda);

    for (unsigned int i = 0; i < last_layer.rows; i++)
    {
        for (unsigned int j = 0; j < last_layer.rows; j++)
        {
            last_layer.dcdz[j] += jacobian[i*last_layer.rows + j] * dcda[i];
        }
    }

    for (unsigned int i = 0; i < last_layer.rows; i++)
    {
        for (unsigned int j = 0; j < last_layer.cols; j++)
        {
            float aj = second_to_last_layer.activations[j];
            last_layer.dcdw[i*last_layer.cols + j] = aj * last_layer.dcdz[i];
        }
    }
    free(jacobian);

    for (unsigned int i = network->nlayers - 2; i >= 1; i--)
    {
        ComputeGradientLayer(
                network->layers[i-1],
                &network->layers[i],
                network->layers[i+1]
                );
    }
}

void GradientDescent(network_t *network, float learning_rate) {
    for (unsigned int i = 1; i < network->nlayers; i++)
    {
        layer_t layer = network->layers[i];
        const unsigned int rows = layer.rows;
        const unsigned int cols = layer.cols;

        for (unsigned int j = 0; j < rows; j++)
        {
            for (unsigned int k = 0; k < cols; k++)
            {
                network->layers[i].weights[cols * j + k] -= layer.dcdw[cols * j + k] * learning_rate;
            }
        }
    }
}

void PrintActivations(network_t network)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < network.nlayers; i++)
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

void PrintGradient(network_t network)
{
    printf("layer activations\n");
    for (unsigned int i = 0; i < network.nlayers; i++)
    {
        layer_t layer = network.layers[i];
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
    for (unsigned int i = 0; i < network.nlayers; i++)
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
