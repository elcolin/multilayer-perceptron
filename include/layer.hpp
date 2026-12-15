#pragma once

#include "initializer.hpp"
#include "perceptron.hpp"

template<typename Activation = Sigmoid>

class Layer
{
    private:
        std::vector<Perceptron<Activation>> _neurons;
    public:
        Layer(std::size_t nIn, std::size_t nOut, std::mt19937& rng)
        {
            if (nOut == 0)
                throw std::invalid_argument("Layer::Layer: number of neurons can't be null");
            _neurons.reserve(nOut);
            for (std::size_t i = 0; i < nOut; i++)
                _neurons.emplace_back(Xavier::generate(nIn, nOut, rng));
        };
        std::vector<double> forward(const std::vector<double> &x) const
        {
            std::vector<double> out;
            out.reserve(_neurons.size());
            for (const auto &neuron : _neurons)
                out.push_back(neuron.forward(x));
            return out;
        };
};