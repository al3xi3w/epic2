#ifndef NN_ACTIVATION_H
#define NN_ACTIVATION_H

#include <cmath>
#include "nn_interfaces.h"
#include "tensor.h"

template <typename T>
class Activation : public Layer<T> {
public:
    virtual ~Activation() = default;
};

template <typename T>
class ReLU : public Activation<T> {
public:
    Tensor<T> forward(const Tensor<T>& input) override {
        this->input_ = input;
        Tensor<T> output(input.shape());
        for (size_t i = 0; i < input.size(); ++i)
            output[i] = input[i] > static_cast<T>(0) ? input[i] : static_cast<T>(0);
        this->output_ = output;
        return output;
    }

    Tensor<T> backward(const Tensor<T>& grad_output) override {
        Tensor<T> grad_input(grad_output.shape());
        for (size_t i = 0; i < grad_output.size(); ++i)
            grad_input[i] = this->input_[i] > static_cast<T>(0) ? grad_output[i] : static_cast<T>(0);
        return grad_input;
    }
};

template <typename T>
class Sigmoid : public Activation<T> {
public:
    Tensor<T> forward(const Tensor<T>& input) override {
        this->input_ = input;
        Tensor<T> output(input.shape());
        for (size_t i = 0; i < input.size(); ++i)
            output[i] = static_cast<T>(1) / (static_cast<T>(1) + std::exp(-input[i]));
        this->output_ = output;
        return output;
    }

    Tensor<T> backward(const Tensor<T>& grad_output) override {
        Tensor<T> grad_input(grad_output.shape());
        for (size_t i = 0; i < grad_output.size(); ++i)
            grad_input[i] = grad_output[i] * this->output_[i] * (static_cast<T>(1) - this->output_[i]);
        return grad_input;
    }
};

#endif // NN_ACTIVATION_H
