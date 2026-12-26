#include "doctest.h"
#include "nn/layer.hpp"

#include <cmath>
#include <random>
#include <vector>

using doctest::Approx;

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
    Layer<Linear>           layer(2, 4, rng);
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
        Layer<Linear> same(2, 4, sameRng);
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
        Layer<Linear>           linear(3, 5, sameRng); // same weights, no activation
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

namespace
{
    // W[j][k] = forward(e_k)[j] - forward(0)[j]  (valable pour Layer<Linear> uniquement)
    std::vector<std::vector<double>> readWeights(Layer<Linear>& layer, std::size_t nIn)
    {
        const std::vector<double>        bias = layer.forward(std::vector<double>(nIn, 0.0));
        std::vector<std::vector<double>> w(bias.size(), std::vector<double>(nIn));
        for (std::size_t k = 0; k < nIn; ++k)
        {
            std::vector<double> e(nIn, 0.0);
            e[k] = 1.0;
            const std::vector<double> out = layer.forward(e);
            for (std::size_t j = 0; j < out.size(); ++j)
                w[j][k] = out[j] - bias[j];
        }
        return w;
    }

    double dot(const std::vector<double>& a, const std::vector<double>& b)
    {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
            s += a[i] * b[i];
        return s;
    }
}

TEST_CASE("Layer backward")
{
    std::mt19937 rng(42);

    SUBCASE("One gradient per input")
    {
        Layer<> layer(3, 5, rng);
        layer.forward({1.0, 2.0, 3.0});
        CHECK(layer.backward({1.0, 1.0, 1.0, 1.0, 1.0}).size() == 3);
    }
    SUBCASE("Linear: input gradient is W^T * grad")
    {
        Layer<Linear>                    layer(2, 3, rng);
        const auto                       w = readWeights(layer, 2);
        const std::vector<double>        g{1.0, -2.0, 0.5};
        layer.forward({0.3, -0.7});
        const std::vector<double> in = layer.backward(g);
        REQUIRE(in.size() == 2);
        for (std::size_t k = 0; k < 2; ++k)
            CHECK(in[k] == Approx(g[0] * w[0][k] + g[1] * w[1][k] + g[2] * w[2][k]));
    }
    SUBCASE("Sigmoid: matches the numerical derivative")
    {
        // L(x) = g . forward(x)   ->   dL/dx_k doit valoir backward(g)[k]
        Layer<Sigmoid>            layer(3, 4, rng);
        const std::vector<double> x{0.3, -0.7, 1.2};
        const std::vector<double> g{1.0, -0.5, 2.0, 0.25};
        const double              h = 1e-6;

        std::vector<double> numeric(3);
        for (std::size_t k = 0; k < 3; ++k)
        {
            std::vector<double> xp = x, xm = x;
            xp[k] += h;
            xm[k] -= h;
            numeric[k] = (dot(g, layer.forward(xp)) - dot(g, layer.forward(xm))) / (2 * h);
        }
        layer.forward(x);
        const std::vector<double> analytic = layer.backward(g);
        REQUIRE(analytic.size() == 3);
        for (std::size_t k = 0; k < 3; ++k)
            CHECK(analytic[k] == Approx(numeric[k]).epsilon(1e-5));
    }
    SUBCASE("Uses the input of the last forward")
    {
        Layer<Sigmoid> layer(2, 2, rng);
        std::mt19937   sameRng(42);
        Layer<Sigmoid> same(2, 2, sameRng);
        layer.forward({5.0, -5.0});
        layer.forward({0.1, 0.2});           // seul ce forward doit compter
        same.forward({0.1, 0.2});
        CHECK(layer.backward({1.0, 1.0}) == same.backward({1.0, 1.0}));
    }
    SUBCASE("Wrong size gradient")
    {
        Layer<> layer(3, 5, rng);
        layer.forward({1.0, 2.0, 3.0});
        CHECK_THROWS_WITH(layer.backward({1.0, 1.0}), doctest::Contains("size"));
    }
}

TEST_CASE("Layer update")
{
    std::mt19937              rng(42);
    Layer<Linear>             layer(2, 3, rng);
    const auto                w = readWeights(layer, 2);
    const std::vector<double> x{0.5, -1.5};
    const std::vector<double> g{1.0, -2.0, 0.5};
    const double              eta = 0.1;

    SUBCASE("One gradient descent step on every neuron") // W -= eta * g x^T,  b -= eta * g
    {
        layer.forward(x);
        layer.backward(g);
        layer.update(eta);
        const auto                after = readWeights(layer, 2);
        const std::vector<double> bias  = layer.forward({0.0, 0.0});
        for (std::size_t j = 0; j < 3; ++j)
        {
            CHECK(bias[j] == Approx(-eta * g[j]));
            for (std::size_t k = 0; k < 2; ++k)
                CHECK(after[j][k] == Approx(w[j][k] - eta * g[j] * x[k]));
        }
    }
    SUBCASE("Learning rate 0 changes nothing")
    {
        const std::vector<double> before = layer.forward(x);
        layer.backward(g);
        layer.update(0.0);
        const std::vector<double> out = layer.forward(x);
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(out[j] == Approx(before[j]));
    }
    SUBCASE("Gradients are reset after update")
    {
        layer.forward(x);
        layer.backward(g);
        layer.update(eta);
        const std::vector<double> after = layer.forward(x);
        layer.update(eta);
        const std::vector<double> out = layer.forward(x);
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(out[j] == Approx(after[j]));
    }
}
