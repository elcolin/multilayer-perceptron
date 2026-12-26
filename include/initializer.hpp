#pragma once

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

struct Xavier {
    static std::vector<double> generate(std::size_t nIn, std::size_t nOut, std::mt19937& rng)
    {
        double a = std::sqrt(6.0 / static_cast<double>(nIn + nOut));
        std::uniform_real_distribution<double> dist(-a, a);

        std::vector<double> weights(nIn);
        for (double& w : weights)
            w = dist(rng);
        return weights;
    };
};   // for sigmoid
struct He     {};