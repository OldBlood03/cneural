#ifndef NEURALNET
#define NEURALNET
#define MAX(x,y) ((x) > (y) ? (x) : (y))

typedef void (*activation_ft)(struct layer_struct*);
typedef void (*derivative_ft)(const struct layer_struct, mat *jacobian);
typedef float(*loss_ft)(const mat_t *targets, const mat_t *data);

typedef enum network_init_t{
    RANDOM,
    ONE = 1,
} network_init_mode;

typedef struct network_structure_t{
    const unsigned int *layer_node_counts;
    activation_ft *activation_functions;
    derivative_ft *prime_functions;

    const unsigned int nlayers;
    loss_ft loss_function;
} network_structure_t;

typedef struct {
    unsigned int rows;
    unsigned int cols;
    float *memory;
} mat_t;

typedef struct grad_layer_t{
    mat_t dcdw;
    mat_t dcdz;
} grad_layer_t;

typedef struct grad_network_t{
    grad_layer_t *layers;
    unsigned int nlayers;
} grad_network_t;

typedef struct layer_t{
    mat_t weights;
    mat_t activations;
    mat_t pre_activations;

    activation_ft activate;
    derivative_ft prime;
} layer_t;

typedef struct network_t{
    layer_t *layers;
    unsigned int nlayers;
    float loss;
    loss_ft loss_function;
} network_t;

float random();

//ACTIVATIONS
void sigma_activation   (layer_t *l);
void relu_activation    (layer_t *l);
void softmax_activation (layer_t *l);

//DERIVATIVES
void sigma_prime   (const layer_t *l, mat_t *out_jacobian);
void softmax_prime (const layer_t *l, mat_t *out_jacobian);

//LOSS FUNCTIONS
float mse(const mat_t *targets, const mat_t *data);

//NETWORK MANIPULATION
network create_network (network_structure_t *structure);
void destroy_network (network_t *net);
void initialize_weights (network_t *net, network_init_mode mode);
void forward(network_t *net, const float *data);

//GRADIENT MANIPULATION
grad_network create_grad_network (const network *network);
void destroy_grad(grad_network_t grad);
void backward(grad_network *grad, const network *network, const mat_t *targets);
void grad_descent(network_t *net, const grad_network_t *grad);

//PRINTING
void print_activations(network_t network);
void print_grads(grad_network_t grad);
void print_weights(network_t network);
#endif //NEURALNET 
