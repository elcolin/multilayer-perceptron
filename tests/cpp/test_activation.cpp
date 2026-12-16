#include "doctest.h"
#include "activation.hpp"

using doctest::Approx;

TEST_CASE("Sigmoid")
{
    struct Sigmoid sig;
    SUBCASE("Apply")
    {
        CHECK(sig.apply(0.0)  == Approx(0.5));
        CHECK(sig.apply(1.0)  == Approx(0.7310585786));
        CHECK(sig.apply(-1.0) == Approx(0.2689414214));
        CHECK(sig.apply(10.0) == Approx(1.0).epsilon(1e-4));
    }
    SUBCASE("Derivative")
    {
        CHECK(sig.derivative(0.0)  == Approx(0.25)); // le maximum
        CHECK(sig.derivative(1.0)  == Approx(0.1966119332));
        CHECK(sig.derivative(-1.0) == Approx(0.1966119332)); // symetrique
    }
}

TEST_CASE("Softmax")
{
    SUBCASE("Known values") // e^1 / (e^1 + e^3) et e^3 / (e^1 + e^3)
    {
        const std::vector<double> p = Softmax::apply({1.0, 3.0});
        REQUIRE(p.size() == 2);
        CHECK(p[0] == Approx(0.1192029220));
        CHECK(p[1] == Approx(0.8807970780));
    }
    SUBCASE("Probabilities between 0 and 1, sum equals 1")
    {
        const std::vector<double> p = Softmax::apply({-2.0, 0.5, 1.0, 4.0});
        REQUIRE(p.size() == 4);
        double sum = 0.0;
        for (double v : p)
        {
            CHECK(v > 0.0);
            CHECK(v < 1.0);
            sum += v;
        }
        CHECK(sum == Approx(1.0));
    }
    SUBCASE("Equal inputs give equal probabilities")
    {
        const std::vector<double> p = Softmax::apply({5.0, 5.0, 5.0, 5.0});
        REQUIRE(p.size() == 4);
        for (double v : p)
            CHECK(v == Approx(0.25));
    }
    SUBCASE("Adding a constant to every input changes nothing")
    {
        const std::vector<double> p = Softmax::apply({1.0, 2.0, 3.0});
        const std::vector<double> q = Softmax::apply({11.0, 12.0, 13.0});
        REQUIRE(p.size() == q.size());
        for (std::size_t i = 0; i < p.size(); ++i)
            CHECK(p[i] == Approx(q[i]));
    }
    SUBCASE("Large positive inputs") // sans "- max" : inf / inf = nan
    {
        const std::vector<double> p = Softmax::apply({1000.0, 1001.0});
        REQUIRE(p.size() == 2);
        CHECK(p[0] == Approx(0.2689414214));
        CHECK(p[1] == Approx(0.7310585786));
    }
    SUBCASE("Large negative inputs") // sans "- max" : 0 / 0 = nan
    {
        const std::vector<double> p = Softmax::apply({-1000.0, -1001.0});
        REQUIRE(p.size() == 2);
        CHECK(p[0] == Approx(0.7310585786));
        CHECK(p[1] == Approx(0.2689414214));
    }
    SUBCASE("Empty vector")
    {
        CHECK_THROWS_WITH(Softmax::apply(std::vector<double>{}), doctest::Contains("empty"));
    }
}
