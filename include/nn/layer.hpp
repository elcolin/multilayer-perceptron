#pragma once

#include "initializer.hpp"
#include "perceptron.hpp"

template<typename Activation = Sigmoid>

class Layer
{
    private:
        std::vector<Perceptron<Activation>> _neurons;
        std::vector<double>                 _input;
        const std::size_t                   _nIn;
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
            _input = x;
            out.reserve(_neurons.size());
            for (auto &neuron : _neurons)
                out.push_back(neuron.forward(x));
            return out;
        };
        // outputGrad : dL/d(sorties de la couche), un par neurone
        // retour     : dL/d(entrees de la couche), l'outputGrad de la couche precedente
        std::vector<double> backward(const std::vector<double>& outputGrad)
        {
            if (outputGrad.size() != _neurons.size())
                throw std::invalid_argument("Layer::backward: wrong size gradient");
            std::vector<double> inputGrad(_nIn, 0.0);
            for (size_t i = 0; i < _neurons.size(); i++)
                _neurons[i].backward(outputGrad[i], inputGrad, _input);
            return inputGrad;
        };
        void update(double const eta)
        {
            for (auto it = _neurons.begin(); it != _neurons.end(); it++)
                it->update(eta);
        }
        std::size_t nIn() const { return _nIn; }
        std::size_t nOut() const { return _neurons.size(); }
        void write(std::ostream& out) const
        {
            for (const auto& neuron : _neurons)
                neuron.write(out);
        }
        void read(std::istream& in)
        {
            for (auto& neuron : _neurons)
                neuron.read(in);
        }
};