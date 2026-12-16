#include "doctest.h"
#include "activation.hpp"
#include "loss.hpp"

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
