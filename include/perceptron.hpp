#pragma once

#include "activation.hpp"
#include <vector>
#include <numeric>
#include <stdexcept>
#include <utility>

template<typename Activation = Sigmoid>
class Perceptron
{
    private:
        std::vector<double>     _weights; // un poids par feature (30)
        std::vector<double>     _gradWeights;
        double                  _bias;
        double                  _gradBias = 0;
        double                  _z;

    public:
        explicit Perceptron(std::vector<double> weights) : _weights(std::move(weights)), _bias(0.0) 
        {
            if (_weights.empty())
                throw std::invalid_argument("Perceptron::Perceptron: number of inputs can't be null");
            _gradWeights.reserve(weights.size());
        }

        double forward(const std::vector<double>& x)
        {
            if (x.empty())
                throw std::invalid_argument("Perceptron::forward: empty input vector");
            if (x.size() != _weights.size())
                throw std::invalid_argument("Perceptron::forward: wrong size vector");
            _z = std::inner_product(x.begin(), x.end(), _weights.begin(), _bias);
            return Activation{}.apply(_z);
        };
        void backward(double grad, std::vector<double> &inputGrad, std::vector<double> const &input)
        {
            const double delta = grad * Activation::derivative(_z);
            for (size_t i = 0; i < input.size(); ++i)
            {
                _gradWeights[i] += delta * input[i];
                inputGrad[i] += delta * _weights[i];
            }
            _gradBias += delta;
        };
        void update(double const eta)
        {
            for (size_t i = 0; i < _weights.size(); i++)
            {
                _weights[i] = _weights[i] - eta * _gradWeights[i];
                _gradWeights[i] = 0;
            }
            _bias = _bias - eta * _gradBias;
        };
};
