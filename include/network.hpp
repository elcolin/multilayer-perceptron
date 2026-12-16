#pragma once
#include "layer.hpp"
#include "activation.hpp"

class Network {

    private:
        Layer<Linear>               _output;
        std::vector<Layer<Sigmoid>> _hidden;
    public:
        Network(size_t nIn, std::vector<std::size_t>& hidden, size_t nOut, std::mt19937& rng)
            : _output(hidden.empty() ? nIn : hidden.back(), nOut, rng)
        {
            for (std::size_t n : hidden)
            {
                _hidden.emplace_back(nIn, n, rng);
                nIn = n;    // la sortie d'une couche est l'entree de la suivante
            }
        };
        std::vector<double> forward(std::vector<double> x) const
        {
            for (const auto& layer : _hidden)
                x = layer.forward(x);
            return Softmax::apply(_output.forward(x));
        }

};