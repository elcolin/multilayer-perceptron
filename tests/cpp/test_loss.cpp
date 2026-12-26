#include "doctest.h"
#include "nn/activation.hpp"
#include "nn/loss.hpp"

#include <cmath>
#include <vector>

using doctest::Approx;

TEST_CASE("CrossEntropy")
{
    const std::vector<double> probs{0.2, 0.8}; // {P(B), P(M)}

    SUBCASE("Known values") // -log(probs[label])
    {
        CHECK(CrossEntropy::apply(probs, 1) == Approx(0.2231435513));
        CHECK(CrossEntropy::apply(probs, 0) == Approx(1.6094379124));
    }
    SUBCASE("Perfect prediction costs 0")
    {
        CHECK(CrossEntropy::apply({1.0, 0.0}, 0) == Approx(0.0));
    }
    SUBCASE("Probability of 0 gives a large but finite cost") // sans std::max : inf
    {
        const double cost = CrossEntropy::apply({1.0, 0.0}, 1);
        CHECK(std::isfinite(cost));
        CHECK(cost > 30.0);
    }
    SUBCASE("Softmax output")
    {
        CHECK(CrossEntropy::apply(Softmax::apply({1.0, 3.0}), 1) == Approx(0.1269280110));
    }
    SUBCASE("Label out of range")
    {
        CHECK_THROWS_WITH(CrossEntropy::apply(probs, 2), doctest::Contains("range"));
    }
    SUBCASE("Empty vector")
    {
        CHECK_THROWS_WITH(CrossEntropy::apply(std::vector<double>{}, 0), doctest::Contains("range"));
    }
}

TEST_CASE("CrossEntropy gradient")
{
    const std::vector<double> probs{0.2, 0.8};

    SUBCASE("Known values") // probs - one_hot(label)
    {
        const std::vector<double> g1 = CrossEntropy::gradient(probs, 1);
        REQUIRE(g1.size() == 2);
        CHECK(g1[0] == Approx(0.2));
        CHECK(g1[1] == Approx(-0.2));

        const std::vector<double> g0 = CrossEntropy::gradient(probs, 0);
        REQUIRE(g0.size() == 2);
        CHECK(g0[0] == Approx(-0.8));
        CHECK(g0[1] == Approx(0.8));
    }
    SUBCASE("Sums to 0 for a softmax output") // sum(p) - 1 = 0
    {
        const std::vector<double> g = CrossEntropy::gradient(Softmax::apply({-1.0, 0.5, 2.0}), 2);
        double sum = 0.0;
        for (double v : g)
            sum += v;
        CHECK(sum == Approx(0.0));
    }
    SUBCASE("Perfect prediction gives a zero gradient")
    {
        for (double v : CrossEntropy::gradient({0.0, 1.0}, 1))
            CHECK(v == Approx(0.0));
    }
    SUBCASE("Matches the numerical derivative of CrossEntropy(Softmax(z))")
    {
        // C'est pour ca que la sortie est Linear : le gradient de CE o Softmax
        // par rapport a z est directement probs - one_hot.
        const std::vector<double> z{0.4, -1.2, 2.5};
        const std::size_t         label = 1;
        const double              h     = 1e-6;
        const std::vector<double> g = CrossEntropy::gradient(Softmax::apply(z), label);
        REQUIRE(g.size() == z.size());
        for (std::size_t k = 0; k < z.size(); ++k)
        {
            std::vector<double> zp = z, zm = z;
            zp[k] += h;
            zm[k] -= h;
            const double numeric = (CrossEntropy::apply(Softmax::apply(zp), label)
                                  - CrossEntropy::apply(Softmax::apply(zm), label)) / (2 * h);
            CHECK(g[k] == Approx(numeric).epsilon(1e-5));
        }
    }
    SUBCASE("Label out of range")
    {
        CHECK_THROWS_WITH(CrossEntropy::gradient(probs, 2), doctest::Contains("range"));
    }
}
