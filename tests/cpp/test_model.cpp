#include "doctest.h"
#include "model.hpp"
#include "test_utils.hpp"

static const model::Info INFO{"train.csv", "valid.csv", 0.01, 3, 42};

TEST_CASE("Model file")
{
    SUBCASE("A loaded model gives exactly the same outputs")
    {
        for (const std::vector<std::size_t>& hidden : {std::vector<std::size_t>{5, 4}, std::vector<std::size_t>{}})
        {
            std::mt19937 rng(42);
            Network      net(3, hidden, 2, rng);
            const std::vector<double> x{0.1, -2.0, 1.0 / 3.0};
            for (int i = 0; i < 3; i++)         // les biais ne sont plus a 0
            {
                net.backward(net.forward(x), 1);
                net.update(0.5);
            }
            TmpFile f("");
            model::save(f.path, net, INFO);
            Network copy = model::load(f.path);
            CHECK(copy.sizes() == net.sizes());
            CHECK(copy.forward(x) == net.forward(x));   // egalite exacte, pas Approx
        }
    }
    SUBCASE("Missing file")
    {
        CHECK_THROWS_WITH(model::load("does_not_exist.txt"), doctest::Contains("cannot open"));
    }
    SUBCASE("Not a model")
    {
        TmpFile f("1,0.5,1.5\n");
        CHECK_THROWS_WITH(model::load(f.path), doctest::Contains("not a model"));
    }
    SUBCASE("Invalid layers")
    {
        for (const char* layers : {"", "layers 2\n", "layers 2 0 2\n", "layers 2 x 2\n", "layers 2 -1 2\n"})
        {
            TmpFile f(std::string("mlp-model 1\n") + layers);
            CHECK_THROWS_WITH(model::load(f.path), doctest::Contains("invalid layers"));
        }
    }
    SUBCASE("Truncated or too long")
    {
        TmpFile cut("mlp-model 1\nlayers 2 2\n0 1 2\n0 1\n");
        CHECK_THROWS_WITH(model::load(cut.path), doctest::Contains("missing or invalid weights"));
        TmpFile extra("mlp-model 1\nlayers 2 2\n0 1 2\n0 1 2\n3\n");
        CHECK_THROWS_WITH(model::load(extra.path), doctest::Contains("too many weights"));
    }
}
