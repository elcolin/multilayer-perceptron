#pragma once

#include "activation.hpp"
#include <istream>
#include <ostream>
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
        explicit Perceptron(std::vector<double> weights)
            : _weights(std::move(weights)), _gradWeights(_weights.size(), 0.0), _bias(0.0)
        {
            if (_weights.empty())
                throw std::invalid_argument("Perceptron::Perceptron: number of inputs can't be null");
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
        // Convention : un gradient porte le nom de ce par rapport a quoi on derive.
        // outputGrad -> dL/d(sortie du neurone), recu de la couche suivante
        //               (contient deja toute la chaine depuis la loss)
        // inputGrad  -> dL/d(entrees), on y accumule notre part ; ce sera
        //               l'outputGrad de la couche precedente
        // input      -> les x vus au dernier forward (dL/dw = delta * x)
        void backward(double outputGrad, std::vector<double>& inputGrad, const std::vector<double>& input)
        {
            const double delta = outputGrad * Activation::derivative(_z);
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
            _gradBias = 0;
        };
        // une ligne : biais puis poids (voir model.hpp)
        void write(std::ostream& out) const
        {
            out << _bias;
            for (double w : _weights)
                out << ' ' << w;
            out << '\n';
        }
        void read(std::istream& in)
        {
            in >> _bias;
            for (double& w : _weights)
                in >> w;
        }
};
