#ifndef NN_LOSS_H
#define NN_LOSS_H

#include <cmath>
#include <algorithm>
#include "tensor.h"

template <typename T>
class Loss {
public:
    virtual ~Loss() = default;
    virtual T forward(const Tensor<T>& y_pred, const Tensor<T>& y_true) = 0;
    virtual Tensor<T> backward(const Tensor<T>& y_pred, const Tensor<T>& y_true) = 0;
};

// --- Mean Squared Error (MSE) ---
template <typename T>
class MSELoss : public Loss<T> {
public:
    T forward(const Tensor<T>& y_pred, const Tensor<T>& y_true) override {
        T loss = 0;
        for (size_t i = 0; i < y_pred.size(); ++i) {
            T diff = y_pred[i] - y_true[i];
            loss += diff * diff;
        }
        return loss / static_cast<T>(y_pred.size());
    }

    Tensor<T> backward(const Tensor<T>& y_pred, const Tensor<T>& y_true) override {
        Tensor<T> grad(y_pred.shape());
        T n = static_cast<T>(y_pred.size());
        for (size_t i = 0; i < y_pred.size(); ++i)
            grad[i] = (2.0 / n) * (y_pred[i] - y_true[i]);
        return grad;
    }
};

// --- Binary Cross Entropy (BCE) ---
template <typename T>
class BCELoss : public Loss<T> {
public:
    T forward(const Tensor<T>& y_pred, const Tensor<T>& y_true) override {
        T loss = 0;
        for (size_t i = 0; i < y_pred.size(); ++i) {
            // Clamp para evitar log(0)
            T p = std::clamp(y_pred[i], static_cast<T>(1e-7), static_cast<T>(1 - 1e-7));
            loss += -(y_true[i] * std::log(p) + (1 - y_true[i]) * std::log(1 - p));
        }
        return loss / static_cast<T>(y_pred.size());
    }

    Tensor<T> backward(const Tensor<T>& y_pred, const Tensor<T>& y_true) override {
        Tensor<T> grad(y_pred.shape());
        T n = static_cast<T>(y_pred.size());
        for (size_t i = 0; i < y_pred.size(); ++i) {
            T p = std::clamp(y_pred[i], static_cast<T>(1e-7), static_cast<T>(1 - 1e-7));
            grad[i] = (p - y_true[i]) / (p * (1 - p) * n);
        }
        return grad;
    }
};

#endif // NN_LOSS_H
