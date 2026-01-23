#ifndef NEURALNET
#define NEURALNET
#define MAX(x,y) ((x) > (y) ? (x) : (y))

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

    void (*activate)(struct layer_t*);
    void (*prime)(const struct layer_t, mat_t *jacobian);
} layer_t;

typedef void (*activation_ft)(layer_t*);
typedef void (*derivative_ft)(const layer_t, mat_t *jacobian);
typedef float(*loss_ft)(const mat_t *targets, const mat_t *data);

typedef enum network_init_mode{
    RANDOM,
    ONE,
} network_init_mode;

typedef struct network_structure_t{
    const unsigned int nlayers;
    const unsigned int *layer_node_counts;
    activation_ft *activation_functions;
    derivative_ft *prime_functions;
} network_structure_t;

typedef struct network_t{
    layer_t *layers;
    unsigned int nlayers;
} network_t;

float scaled_random();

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
network_t create_network (const network_structure_t *structure);
void destroy_network (network_t *net);
void initialize_weights (network_t *net, network_init_mode mode);
void forward(network_t *net, const mat_t *data);

//GRADIENT MANIPULATION
grad_network_t create_grad_network (const network_t *network);
void destroy_grad(grad_network_t *grad);
void backward(grad_network_t *grad, const network_t *network, const mat_t *targets);
void grad_descent(network_t *net, const grad_network_t *grad);

//PRINTING
void print_activations(const network_t *network);
void print_grads(const grad_network_t *grad);
void print_weights(const network_t *network);
#endif //NEURALNET 
