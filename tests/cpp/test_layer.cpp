#include "doctest.h"
#include "layer.hpp"

#include <cmath>
#include <random>
#include <vector>

using doctest::Approx;

namespace
{
    // Returns z unchanged: with a one-hot input, the output is the weight itself
    struct Identity
    {
        static double apply(double z) { return z; }
    };
}

TEST_CASE("Layer constructor")
{
    std::mt19937 rng(42);

    SUBCASE("Number of inputs equals 0")
    {
        CHECK_THROWS_AS(Layer<>(0, 3, rng), std::invalid_argument);
    }
    SUBCASE("Number of neurons equals 0")
    {
        CHECK_THROWS_AS(Layer<>(3, 0, rng), std::invalid_argument);
    }
}

TEST_CASE("Layer weights")
{
    std::mt19937              rng(42);
    Layer<Identity>           layer(2, 4, rng);
    const std::vector<double> w0 = layer.forward({1.0, 0.0}); // first weight of each neuron
    const std::vector<double> w1 = layer.forward({0.0, 1.0}); // second weight of each neuron
    REQUIRE(w0.size() == 4);
    REQUIRE(w1.size() == 4);

    SUBCASE("Within the Xavier bounds")
    {
        const double a = std::sqrt(6.0 / (2 + 4));
        for (std::size_t i = 0; i < 4; ++i)
        {
            CHECK(std::abs(w0[i]) <= a);
            CHECK(std::abs(w1[i]) <= a);
        }
    }
    SUBCASE("Different for each neuron") // fails if rng is passed by copy
    {
        for (std::size_t i = 0; i < 4; ++i)
            for (std::size_t j = i + 1; j < 4; ++j)
                CHECK(w0[i] != w0[j]);
    }
    SUBCASE("Same seed, same weights")
    {
        std::mt19937    sameRng(42);
        Layer<Identity> same(2, 4, sameRng);
        CHECK(same.forward({1.0, 0.0}) == w0);
        CHECK(same.forward({0.0, 1.0}) == w1);
    }
}

TEST_CASE("Layer forward")
{
    std::mt19937 rng(42);
    Layer<>      layer(3, 5, rng);

    SUBCASE("One output per neuron")
    {
        CHECK(layer.forward({1.0, 2.0, 3.0}).size() == 5);
    }
    SUBCASE("Zero input gives 0.5") // bias is 0, so z = 0 and sigmoid(0) = 0.5
    {
        for (double out : layer.forward({0.0, 0.0, 0.0}))
            CHECK(out == Approx(0.5));
    }
    SUBCASE("Applies the activation to each weighted sum")
    {
        std::mt19937              sameRng(42);
        Layer<Identity>           linear(3, 5, sameRng); // same weights, no activation
        const std::vector<double> x{1.0, 2.0, 3.0};
        const std::vector<double> z   = linear.forward(x);
        const std::vector<double> out = layer.forward(x);
        REQUIRE(z.size() == out.size());
        for (std::size_t i = 0; i < z.size(); ++i)
            CHECK(out[i] == Approx(Sigmoid::apply(z[i])));
    }
    SUBCASE("Empty vector")
    {
        CHECK_THROWS_WITH(layer.forward(std::vector<double>{}), doctest::Contains("empty"));
    }
    SUBCASE("Wrong size vector")
    {
        CHECK_THROWS_WITH(layer.forward(std::vector<double>{1.0}), doctest::Contains("size"));
    }
}
