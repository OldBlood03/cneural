#ifndef ACTIVATIONS
#define ACTIVATIONS
#define MAX(x,y) ((x) > (y) ? (x) : (y))
float sigma (float x) {
    return 1 / (1 + exp(-x));
}


float relu (float x) {
    return MAX(x, 0);
}

void softmax (
        const float *in_layer,
        unsigned int len_in_layer,
        float *out_layer,
        unsigned int len_out_layer
){
    float sum = 0;
    for (unsigned int i = 0; i < len_in_layer; i++){
        sum += exp(in_layer[i]);
    }
    for (unsigned int i = 0; i < len_out_layer; i++){
        out_layer[i] = exp(in_layer[i]) / sum;
    }
}

#endif //ACTIVATIONS
