#include "doctest.h"
#include "nn/network.hpp"

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

using doctest::Approx;

TEST_CASE("Network constructor")
{
    std::mt19937 rng(42);

    SUBCASE("Number of inputs equals 0")
    {
        std::vector<std::size_t> hidden{4};
        CHECK_THROWS_AS(Network(0, hidden, 2, rng), std::invalid_argument);
    }
    SUBCASE("Number of outputs equals 0")
    {
        std::vector<std::size_t> hidden{4};
        CHECK_THROWS_AS(Network(3, hidden, 0, rng), std::invalid_argument);
    }
    SUBCASE("Hidden layer without neurons")
    {
        std::vector<std::size_t> hidden{4, 0, 5};
        CHECK_THROWS_AS(Network(3, hidden, 2, rng), std::invalid_argument);
    }
}

TEST_CASE("Network forward")
{
    std::mt19937              rng(42);
    std::vector<std::size_t>  hidden{4, 5}; // tailles differentes : detecte un mauvais enchainement
    Network             net(3, hidden, 2, rng);
    const std::vector<double> x{1.0, -2.0, 0.5};

    SUBCASE("One probability per class, sum equals 1")
    {
        const std::vector<double> probs = net.forward(x);
        REQUIRE(probs.size() == 2);
        CHECK(probs[0] > 0.0);
        CHECK(probs[1] > 0.0);
        CHECK(probs[0] + probs[1] == Approx(1.0));
    }
    SUBCASE("Chains the layers, then applies softmax")
    {
        // Memes poids que net : Network construit la sortie avant les couches cachees
        std::mt19937         sameRng(42);
        Layer<Linear>  output(5, 2, sameRng);
        Layer<Sigmoid> hidden1(3, 4, sameRng);
        Layer<Sigmoid> hidden2(4, 5, sameRng);
        const std::vector<double> expected =
            Softmax::apply(output.forward(hidden2.forward(hidden1.forward(x))));
        const std::vector<double> probs = net.forward(x);
        REQUIRE(probs.size() == expected.size());
        for (std::size_t i = 0; i < probs.size(); ++i)
            CHECK(probs[i] == Approx(expected[i]));
    }
    SUBCASE("Same seed, same output")
    {
        std::mt19937  sameRng(42);
        Network same(3, hidden, 2, sameRng);
        CHECK(same.forward(x) == net.forward(x));
    }
    SUBCASE("Different inputs give different outputs")
    {
        CHECK(net.forward({-1.0, 2.0, -0.5}) != net.forward(x));
    }
    SUBCASE("No hidden layer")
    {
        std::vector<std::size_t>  none;
        Network             direct(3, none, 2, rng);
        const std::vector<double> probs = direct.forward(x);
        REQUIRE(probs.size() == 2);
        CHECK(probs[0] + probs[1] == Approx(1.0));
    }
    SUBCASE("Empty vector")
    {
        CHECK_THROWS_WITH(net.forward(std::vector<double>{}), doctest::Contains("empty"));
    }
    SUBCASE("Wrong size vector")
    {
        CHECK_THROWS_WITH(net.forward(std::vector<double>{1.0}), doctest::Contains("size"));
    }
}

namespace
{
    std::size_t argmax(const std::vector<double>& v)
    {
        std::size_t best = 0;
        for (std::size_t i = 1; i < v.size(); ++i)
            if (v[i] > v[best])
                best = i;
        return best;
    }

    // Un pas de descente de gradient stochastique sur un exemple
    double step(Network& net, const std::vector<double>& x, std::size_t label, double eta)
    {
        const std::vector<double> probs = net.forward(x);
        net.backward(probs, label);
        net.update(eta);
        return CrossEntropy::apply(probs, label);
    }
}

TEST_CASE("Network backward / update")
{
    std::mt19937              rng(42);
    std::vector<std::size_t>  hidden{4, 3};
    Network                   net(2, hidden, 2, rng);
    const std::vector<double> x{0.5, -1.0};

    SUBCASE("Backward alone does not change the output")
    {
        const std::vector<double> before = net.forward(x);
        net.backward(before, 1);
        CHECK(net.forward(x) == before);
    }
    SUBCASE("Learning rate 0 changes nothing")
    {
        const std::vector<double> before = net.forward(x);
        net.backward(before, 1);
        net.update(0.0);
        const std::vector<double> after = net.forward(x);
        for (std::size_t i = 0; i < 2; ++i)
            CHECK(after[i] == Approx(before[i]));
    }
    SUBCASE("One step lowers the loss on that example")
    {
        const double lossBefore = step(net, x, 1, 0.1);
        const double lossAfter  = CrossEntropy::apply(net.forward(x), 1);
        CHECK(lossAfter < lossBefore);
    }
    SUBCASE("One step raises the probability of the right class")
    {
        const double before = net.forward(x)[0];
        step(net, x, 0, 0.1);
        CHECK(net.forward(x)[0] > before);
    }
    SUBCASE("Repeated steps on one example drive the loss to 0")
    {
        for (int i = 0; i < 300; ++i)
            step(net, x, 1, 0.5);
        CHECK(CrossEntropy::apply(net.forward(x), 1) < 0.05);
    }
    SUBCASE("Label out of range")
    {
        CHECK_THROWS_WITH(net.backward(net.forward(x), 2), doctest::Contains("range"));
    }
}

TEST_CASE("Network learns a separable dataset")
{
    // Classe 1 si x0 + x1 > 0, sinon classe 0
    const std::vector<std::vector<double>> X{
        { 1.0,  1.0}, { 2.0, -0.5}, { 0.5,  1.5}, { 1.5,  0.2},
        {-1.0, -1.0}, {-2.0,  0.5}, {-0.5, -1.5}, {-1.5, -0.2}};
    const std::vector<std::size_t> y{1, 1, 1, 1, 0, 0, 0, 0};

    std::mt19937             rng(42);
    std::vector<std::size_t> hidden{4, 4};
    Network                  net(2, hidden, 2, rng);

    double firstEpochLoss = 0.0, lastEpochLoss = 0.0;
    for (int epoch = 0; epoch < 500; ++epoch)
    {
        double loss = 0.0;
        for (std::size_t i = 0; i < X.size(); ++i)
            loss += step(net, X[i], y[i], 0.1);
        loss /= X.size();
        if (epoch == 0)
            firstEpochLoss = loss;
        lastEpochLoss = loss;
    }

    CHECK(lastEpochLoss < firstEpochLoss);
    CHECK(lastEpochLoss < 0.1);
    for (std::size_t i = 0; i < X.size(); ++i)
    {
        CAPTURE(i);
        CHECK(argmax(net.forward(X[i])) == y[i]);
    }
}
