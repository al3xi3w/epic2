#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <vector>
#include <iostream>
#include "tensor.h"
#include "nn_dense.h"
#include "nn_activation.h"
#include "nn_loss.h"

template <typename T>
class NeuralNetwork {
private:
    std::vector<Layer<T>*> layers_;
    Loss<T>* loss_ = nullptr;
    T learning_rate_;

public:
    NeuralNetwork(T lr = 0.1) : learning_rate_(lr) {}

    void add(Layer<T>* layer) {
        layers_.push_back(layer);
    }

    void compile(Loss<T>* loss) {
        loss_ = loss;
    }

    Tensor<T> forward(const Tensor<T>& x) {
        Tensor<T> out = x;
        for (auto* layer : layers_)
            out = layer->forward(out);
        return out;
    }

    void backward(const Tensor<T>& grad) {
        Tensor<T> grad_current = grad;
        for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i)
            grad_current = layers_[i]->backward(grad_current);
    }

    void update() {
        for (auto* layer : layers_) {
            auto* dense = dynamic_cast<Dense<T>*>(layer);
            if (dense)
                dense->update(learning_rate_);
        }
    }

    void fit(const Tensor<T>& x, const Tensor<T>& y, int epochs = 1000) {
        for (int epoch = 0; epoch < epochs; ++epoch) {
            T total_loss = 0;

            // Forward
            Tensor<T> y_pred = forward(x);

            // Compute loss
            total_loss = loss_->forward(y_pred, y);

            // Backward
            Tensor<T> grad = loss_->backward(y_pred, y);
            backward(grad);

            // Update weights
            update();

            if (epoch % 100 == 0)
                std::cout << "Epoch " << epoch << " - Loss: " << total_loss << std::endl;
        }
    }

    Tensor<T> predict(const Tensor<T>& x) {
        Tensor<T> out = forward(x);
        Tensor<T> preds(out.shape());
        for (size_t i = 0; i < out.size(); ++i)
            preds[i] = (out[i] > static_cast<T>(0.5)) ? static_cast<T>(1) : static_cast<T>(0);
        return preds;
    }
};

#endif // NEURAL_NETWORK_H
