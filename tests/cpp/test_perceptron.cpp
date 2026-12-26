#include "doctest.h"
#include "nn/perceptron.hpp"

TEST_CASE("Constructor")
{
    SUBCASE("Input number equals 0")
    {
        CHECK_THROWS_WITH(Perceptron<>(std::vector<double>{}), doctest::Contains("null"));
    }
}

using doctest::Approx;

TEST_CASE("forward")
{
    Perceptron<>        p(std::vector<double>(3, 0.0)); // setup refait pour chaque SUBCASE
    std::vector<double> x{1.0, 2.0, 3.0};
    SUBCASE("Empty vector")
    {
        std::vector<double> e;
        CHECK_THROWS_WITH(p.forward(e), doctest::Contains("empty"));
    }
    SUBCASE("Wrong size vector")
    {
        std::vector<double> s{1.0};
        CHECK_THROWS_WITH(p.forward(s), doctest::Contains("size"));
    }
    SUBCASE("Forward")
    {
        CHECK(p.forward(x) == Approx(0.5));
    }
}
// Les poids ne sont pas accessibles : on les lit par le comportement de forward.
// Avec Linear et un biais b :  forward(0) = b,  forward(e_k) = w_k + b.

TEST_CASE("Perceptron backward")
{
    const std::vector<double> x{1.0, 1.0};
    std::vector<double>       inputGrad(2, 0.0);

    SUBCASE("Input gradient, linear activation") // inputGrad[i] += grad * w[i]
    {
        Perceptron<Linear> p({1.0, 2.0});
        p.forward(x);
        p.backward(3.0, inputGrad, x);
        CHECK(inputGrad[0] == Approx(3.0));
        CHECK(inputGrad[1] == Approx(6.0));
    }
    SUBCASE("Adds to inputGrad instead of overwriting it") // tous les neurones d'une couche y contribuent
    {
        Perceptron<Linear> p({1.0, 2.0});
        inputGrad = {10.0, 20.0};
        p.forward(x);
        p.backward(3.0, inputGrad, x);
        CHECK(inputGrad[0] == Approx(13.0));
        CHECK(inputGrad[1] == Approx(26.0));
    }
    SUBCASE("Uses the derivative at the z of the last forward")
    {
        Perceptron<Sigmoid> p({1.0, 1.0});
        p.forward(x);                       // z = 1 + 1 + 0 = 2
        p.backward(1.0, inputGrad, x);      // delta = sigmoid'(2), puis * w = 1
        CHECK(inputGrad[0] == Approx(Sigmoid::derivative(2.0)));
        CHECK(inputGrad[1] == Approx(Sigmoid::derivative(2.0)));
    }
    SUBCASE("z changes with the input")
    {
        Perceptron<Sigmoid> p({1.0, 1.0});
        p.forward({0.0, 0.0});              // z = 0
        p.backward(1.0, inputGrad, {0.0, 0.0});
        CHECK(inputGrad[0] == Approx(Sigmoid::derivative(0.0)));
    }
    SUBCASE("Backward alone does not change the output")
    {
        Perceptron<Linear> p({1.0, 2.0});
        const double before = p.forward(x);
        p.backward(5.0, inputGrad, x);
        CHECK(p.forward(x) == Approx(before));
    }
}

TEST_CASE("Perceptron update")
{
    const std::vector<double> x{1.0, 2.0};
    Perceptron<Linear>        p({0.5, -1.0});
    std::vector<double>       inputGrad(2, 0.0);

    SUBCASE("One gradient descent step") // w -= eta * grad * x,  b -= eta * grad
    {
        p.forward(x);
        p.backward(1.0, inputGrad, x);
        p.update(0.1);
        // w = {0.5 - 0.1, -1.0 - 0.2} = {0.4, -1.2},  b = -0.1
        CHECK(p.forward({0.0, 0.0}) == Approx(-0.1));
        CHECK(p.forward({1.0, 0.0}) == Approx(0.4 - 0.1));
        CHECK(p.forward({0.0, 1.0}) == Approx(-1.2 - 0.1));
    }
    SUBCASE("Negative gradient moves the weights up")
    {
        p.forward(x);
        p.backward(-1.0, inputGrad, x);
        p.update(0.1);
        CHECK(p.forward({0.0, 0.0}) == Approx(0.1));
        CHECK(p.forward({1.0, 0.0}) == Approx(0.6 + 0.1));
    }
    SUBCASE("Learning rate 0 changes nothing")
    {
        const double before = p.forward(x);
        p.backward(1.0, inputGrad, x);
        p.update(0.0);
        CHECK(p.forward(x) == Approx(before));
    }
    SUBCASE("Update without backward changes nothing") // gradients initialises a 0
    {
        const double before = p.forward(x);
        p.update(0.1);
        CHECK(p.forward(x) == Approx(before));
    }
    SUBCASE("Gradients add up until update") // mini-batch : deux backward = somme
    {
        p.forward(x);
        p.backward(1.0, inputGrad, x);
        p.backward(1.0, inputGrad, x);
        p.update(0.1);
        // w = {0.5 - 0.2, -1.0 - 0.4} = {0.3, -1.4},  b = -0.2
        CHECK(p.forward({0.0, 0.0}) == Approx(-0.2));
        CHECK(p.forward({1.0, 0.0}) == Approx(0.3 - 0.2));
        CHECK(p.forward({0.0, 1.0}) == Approx(-1.4 - 0.2));
    }
    SUBCASE("Gradients are reset after update") // sinon le pas precedent est rejoue
    {
        p.forward(x);
        p.backward(1.0, inputGrad, x);
        p.update(0.1);
        const double after = p.forward(x);
        p.update(0.1);
        CHECK(p.forward(x) == Approx(after));
    }
    SUBCASE("Repeated steps reach a target") // erreur (y - t)^2 / 2  ->  grad = y - t
    {
        const double target = 3.0;
        for (int i = 0; i < 200; ++i)
        {
            const double y = p.forward(x);
            p.backward(y - target, inputGrad, x);
            p.update(0.05);
        }
        CHECK(p.forward(x) == Approx(target).epsilon(1e-3));
    }
}
