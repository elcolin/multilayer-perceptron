#pragma once

#include "initializer.hpp"
#include "perceptron.hpp"

template<typename Activation = Sigmoid>

class Layer
{
    private:
        std::vector<Perceptron<Activation>> _neurons;
        const std::size_t                   _nIn;
        std::vector<double>                 _input;
    public:
        Layer(const std::size_t nIn, const std::size_t nOut, std::mt19937& rng) : _nIn(nIn)
        {
            if (nOut == 0)
                throw std::invalid_argument("Layer::Layer: number of neurons can't be null");
            _neurons.reserve(nOut);
            for (std::size_t i = 0; i < nOut; i++)
                _neurons.emplace_back(Xavier::generate(nIn, nOut, rng));
        };
        std::vector<double> forward(const std::vector<double> &x)
        {
            std::vector<double> out;
            out.reserve(_neurons.size());
            for (auto &neuron : _neurons)
                out.push_back(neuron.forward(x));
            _input = out;
            return out;
        };
        std::vector<double> backward(std::vector<double> grad)
        {
            std::vector<double> inputGrad(_nIn, 0.0);
            for (size_t i = 0; i < _neurons.size(); i++)
                inputGrad.push_back(_neurons[i].backward(grad, _input[i]));
            return inputGrad;
        };
};