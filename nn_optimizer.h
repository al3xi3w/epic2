#ifndef NN_OPTIMIZER_H
#define NN_OPTIMIZER_H

#include <cmath>
#include <vector>
#include "tensor.h"

template <typename T>
class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void update(Tensor<T>& param, const Tensor<T>& grad, size_t layer_index = 0) = 0;
};

// --- SGD Optimizer ---
template <typename T>
class SGD : public Optimizer<T> {
private:
    T lr_;
public:
    explicit SGD(T learning_rate = 0.01) : lr_(learning_rate) {}

    void update(Tensor<T>& param, const Tensor<T>& grad, size_t = 0) override {
        for (size_t i = 0; i < param.size(); ++i)
            param[i] -= lr_ * grad[i];
    }
};

// --- Adam Optimizer ---
template <typename T>
class Adam : public Optimizer<T> {
private:
    T lr_;
    T beta1_;
    T beta2_;
    T eps_;
    std::vector<Tensor<T>> m_;  // first moment
    std::vector<Tensor<T>> v_;  // second moment
    size_t t_;

public:
    Adam(T lr = 0.001, T b1 = 0.9, T b2 = 0.999, T eps = 1e-8)
        : lr_(lr), beta1_(b1), beta2_(b2), eps_(eps), t_(0) {}

    void ensure_state(size_t idx, const Tensor<T>& param) {
        if (m_.size() <= idx) {
            m_.resize(idx + 1, Tensor<T>(param.shape(), static_cast<T>(0)));
            v_.resize(idx + 1, Tensor<T>(param.shape(), static_cast<T>(0)));
        }
    }

    void update(Tensor<T>& param, const Tensor<T>& grad, size_t layer_index = 0) override {
        ensure_state(layer_index, param);
        ++t_;
        Tensor<T>& m = m_[layer_index];
        Tensor<T>& v = v_[layer_index];

        for (size_t i = 0; i < param.size(); ++i) {
            m[i] = beta1_ * m[i] + (1 - beta1_) * grad[i];
            v[i] = beta2_ * v[i] + (1 - beta2_) * grad[i] * grad[i];

            T m_hat = m[i] / (1 - std::pow(beta1_, static_cast<T>(t_)));
            T v_hat = v[i] / (1 - std::pow(beta2_, static_cast<T>(t_)));

            param[i] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
        }
    }
};

#endif // NN_OPTIMIZER_H
