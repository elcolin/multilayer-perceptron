#pragma once
#include <cmath>
#include <vector>
#include <algorithm>
#include <stdexcept>
// Une fonction d'activation = une struct avec deux fonctions statiques :
//   - apply(z)      : f(z)
//   - derivative(z) : f'(z), utile pour la descente de gradient
// Pour en creer une nouvelle, il suffit d'ecrire une struct avec ces deux methodes.

struct Linear
{
    static double apply(double z) { return z; };
    static double derivative(double z) 
    {
        (void) z;
        return 1;
    };
};

struct Sigmoid
{
    static double apply(double z) 
    {
        return 1.0 / (1.0 + std::exp(-z));
    };
    static double derivative(double z)
    {
        double sig = apply(z);
        return sig * (1 - sig);
    }
};

struct Softmax
{
    // z de toute la couche -> probabilites (somme = 1)
    static std::vector<double> apply(const std::vector<double>& z)
    {
        if (z.empty())
            throw std::invalid_argument("Softmax::apply: empty input vector");

        const double max = *std::max_element(z.begin(), z.end());
        std::vector<double> out;
        out.reserve(z.size());

        double sum = 0.0;
        for (double v : z)
        {
            out.push_back(std::exp(v - max));   // - max : evite exp(1000) = inf
            sum += out.back();
        }
        for (double& p : out)
            p /= sum;
        return out;
    }
};