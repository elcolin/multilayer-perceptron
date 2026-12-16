#include "doctest.h"
#include "network.hpp"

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
    const Network             net(3, hidden, 2, rng);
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
        const Layer<Linear>  output(5, 2, sameRng);
        const Layer<Sigmoid> hidden1(3, 4, sameRng);
        const Layer<Sigmoid> hidden2(4, 5, sameRng);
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
        const Network same(3, hidden, 2, sameRng);
        CHECK(same.forward(x) == net.forward(x));
    }
    SUBCASE("Different inputs give different outputs")
    {
        CHECK(net.forward({-1.0, 2.0, -0.5}) != net.forward(x));
    }
    SUBCASE("No hidden layer")
    {
        std::vector<std::size_t>  none;
        const Network             direct(3, none, 2, rng);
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
