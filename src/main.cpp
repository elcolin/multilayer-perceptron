#include "network.hpp"
#include "perceptron.hpp"

#include <iostream>
#include <random>
#include <vector>

// Bac a sable pour le debugger : un pas forward / backward / update,
// d'abord sur un perceptron seul, puis sur un reseau complet.
// Mettre des breakpoints dans perceptron.hpp / layer.hpp et lancer
// "Debug mlp" depuis VS Code (ou : lldb ./mlp_debug).

static void perceptronStep()
{
    std::cout << "--- Perceptron ---\n";
    Perceptron<Sigmoid>       p({0.5, -1.0});
    const std::vector<double> x{1.0, 2.0};
    std::vector<double>       inputGrad(x.size(), 0.0);

    std::cout << "forward  : " << p.forward(x) << '\n';
    p.backward(1.0, inputGrad, x);
    std::cout << "inputGrad: " << inputGrad[0] << ", " << inputGrad[1] << '\n';
    p.update(0.1);
    std::cout << "forward  : " << p.forward(x) << " (apres update)\n";
}

static void networkStep()
{
    std::cout << "--- Network ---\n";
    std::mt19937              rng(42);
    std::vector<std::size_t>  hidden{4, 3};
    Network                   net(2, hidden, 2, rng);
    const std::vector<double> x{0.5, -1.0};
    const std::size_t         label = 1;

    std::vector<double> probs = net.forward(x);
    std::cout << "loss     : " << CrossEntropy::apply(probs, label) << '\n';
    net.backward(probs, label);
    net.update(0.1);
    probs = net.forward(x);
    std::cout << "loss     : " << CrossEntropy::apply(probs, label) << " (apres update)\n";
}

int main()
{
    perceptronStep();
    networkStep();
    return 0;
}
