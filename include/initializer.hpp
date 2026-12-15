#pragma once

#include <cstddef>
#include <random>
#include <vector>

struct Xavier {
    static std::vector<double> generate(double nIn, double nOut, std::mt19937& rng)
    {
        double a = sqrt(6.0 / (nIn + nOut));
        std::uniform_real_distribution<double> dist(-a, a);

        std::vector<double> weights(nIn);
        for (double& w : weights)
            w = dist(rng);
        return weights;
    };
};   // for sigmoid
struct He     {};