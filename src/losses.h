#ifndef LOSSES
#define LOSSES

float MSE(const float *yhat, const float *y, unsigned int len) {
    float mse = 0;
    for (unsigned int i = 0; i < len; i++){
        mse += (y[i]-yhat[i])*(y[i]-yhat[i]);
    }
    return mse/len;
}

#endif //LOSSES
