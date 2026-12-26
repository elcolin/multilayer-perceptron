#pragma once
#include "layer.hpp"
#include "activation.hpp"
#include "loss.hpp"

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
        std::vector<double> forward(std::vector<double> x)
        {
            for (auto& layer : _hidden)
                x = layer.forward(x);
            return Softmax::apply(_output.forward(x));
        }
        void backward(const std::vector<double>& probs, std::size_t label)
        {
            std::vector<double> grad = _output.backward(CrossEntropy::gradient(probs, label));
            for (auto it = _hidden.rbegin(); it != _hidden.rend(); ++it)
                grad = it->backward(grad);
        }
        void update(const double eta)
        {
            _output.update(eta);
            for (auto it = _hidden.begin(); it != _hidden.end(); it++)
                it->update(eta);
        }

};