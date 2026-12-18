#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

// Entropie croisee (log loss) : -log(probabilite donnee a la bonne classe)
struct CrossEntropy
{
    // probs : sortie du softmax pour UN exemple, {P(B), P(M)}
    // label : la bonne classe (0 = B, 1 = M)
    static double apply(const std::vector<double>& probs, std::size_t label)
    {
        if (label >= probs.size())
            throw std::invalid_argument("CrossEntropy::apply: label out of range");
        return -std::log(std::max(probs[label], 1e-15)); // evite log(0) = -inf
    }
    static std::vector<double> gradient(std::vector<double> probs, std::size_t label)
    {
        if (label >= probs.size())
            throw std::invalid_argument("CrossEntropy::gradient: label out of range");
        probs[label] -= 1.0;   // y vaut 1 pour la bonne classe, 0 ailleurs
        return probs;
    }
};
