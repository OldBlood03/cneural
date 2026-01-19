#ifndef ACTIVATIONS
#define ACTIVATIONS
#define MAX(x,y) ((x) > (y) ? (x) : (y))
void sigma (float *layer, unsigned int len) {
    for (unsigned int i = 0; i < len; i++){
        layer[i] = 1 / (1 + exp(-layer[i]));
    }
}

void relu (float *layer, unsigned int len) {
    for (unsigned int i = 0; i < len; i++){
        layer[i] =MAX(layer[i], 0);
    }
}

void softmax (float *layer, unsigned int len){
    float sum = 0;
    for (unsigned int i = 0; i < len; i++){
        sum += exp(layer[i]);
    }
    for (unsigned int i = 0; i < len; i++){
        layer[i] = exp(layer[i]) / sum;
    }
}

#endif //ACTIVATIONS
