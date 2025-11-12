#ifndef NN_DENSE_H
#define NN_DENSE_H

#include <random>
#include "nn_interfaces.h"
#include "tensor.h"

template <typename T>
class Dense : public Layer<T> {
private:
    Tensor<T> weights_;
    Tensor<T> bias_;
    Tensor<T> grad_weights_;
    Tensor<T> grad_bias_;

public:
    Dense(size_t input_size, size_t output_size) {
        // Inicialización aleatoria (Xavier simple)
        std::default_random_engine gen(std::random_device{}());
        std::uniform_real_distribution<T> dist(-1.0 / std::sqrt(input_size),
                                               1.0 / std::sqrt(input_size));

        weights_ = Tensor<T>({input_size, output_size});
        bias_ = Tensor<T>({output_size});

        for (size_t i = 0; i < weights_.size(); ++i)
            weights_[i] = dist(gen);
        for (size_t i = 0; i < bias_.size(); ++i)
            bias_[i] = static_cast<T>(0);
    }

    // --- Forward Pass ---
    Tensor<T> forward(const Tensor<T>& input) override {
        this->input_ = input;
        size_t batch = input.shape()[0];
        size_t in_features = input.shape()[1];
        size_t out_features = bias_.shape()[0];

        Tensor<T> output({batch, out_features});
        for (size_t i = 0; i < batch; ++i) {
            for (size_t j = 0; j < out_features; ++j) {
                T sum = 0;
                for (size_t k = 0; k < in_features; ++k)
                    sum += input(i, k) * weights_(k, j);
                output(i, j) = sum + bias_[j];
            }
        }
        this->output_ = output;
        return output;
    }

    // --- Backward Pass ---
    Tensor<T> backward(const Tensor<T>& grad_output) override {
        size_t batch = this->input_.shape()[0];
        size_t in_features = this->input_.shape()[1];
        size_t out_features = grad_output.shape()[1];

        grad_weights_ = Tensor<T>({in_features, out_features});
        grad_bias_ = Tensor<T>({out_features});
        Tensor<T> grad_input({batch, in_features});

        // Gradiente de pesos
        for (size_t i = 0; i < in_features; ++i) {
            for (size_t j = 0; j < out_features; ++j) {
                T sum = 0;
                for (size_t b = 0; b < batch; ++b)
                    sum += this->input_(b, i) * grad_output(b, j);
                grad_weights_(i, j) = sum / static_cast<T>(batch);
            }
        }

        // Gradiente de bias
        for (size_t j = 0; j < out_features; ++j) {
            T sum = 0;
            for (size_t b = 0; b < batch; ++b)
                sum += grad_output(b, j);
            grad_bias_[j] = sum / static_cast<T>(batch);
        }

        // Gradiente respecto al input
        for (size_t b = 0; b < batch; ++b) {
            for (size_t i = 0; i < in_features; ++i) {
                T sum = 0;
                for (size_t j = 0; j < out_features; ++j)
                    sum += grad_output(b, j) * weights_(i, j);
                grad_input(b, i) = sum;
            }
        }

        return grad_input;
    }

    // --- Actualización de pesos ---
    void update(T learning_rate) {
        for (size_t i = 0; i < weights_.size(); ++i)
            weights_[i] -= learning_rate * grad_weights_[i];
        for (size_t i = 0; i < bias_.size(); ++i)
            bias_[i] -= learning_rate * grad_bias_[i];
    }

    // Getters (para tests)
    const Tensor<T>& weights() const { return weights_; }
    const Tensor<T>& bias() const { return bias_; }
    const Tensor<T>& grad_weights() const { return grad_weights_; }
    const Tensor<T>& grad_bias() const { return grad_bias_; }
};

#endif // NN_DENSE_H
