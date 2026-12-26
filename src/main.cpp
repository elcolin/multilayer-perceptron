#include "argparse/argparse.hpp"
#include "dataset.hpp"
#include "display.hpp"
#include "history.hpp"
#include "metrics.hpp"
#include "model.hpp"
#include "nn/network.hpp"

#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <optional>
#include <random>
#include <unistd.h>
#include <vector>

// Classe predite = celle qui a la plus grande probabilite.
static bool isCorrect(const std::vector<double>& probs, std::size_t label)
{
    const auto best = std::max_element(probs.begin(), probs.end()) - probs.begin();
    return static_cast<std::size_t>(best) == label;
}

// Loss et accuracy sur un jeu de donnees, sans backward : les poids ne bougent pas.
static Metrics evaluate(Network& net, const Dataset& data)
{
    double      loss    = 0.0;
    std::size_t correct = 0;
    for (std::size_t i = 0; i < data.X.size(); i++)
    {
        const std::vector<double> probs = net.forward(data.X[i]);
        loss += CrossEntropy::apply(probs, data.y[i]);
        correct += isCorrect(probs, data.y[i]);
    }
    return {loss / data.X.size(), static_cast<double>(correct) / data.X.size()};
}

// --predict : recharge un modele et le mesure sur un CSV, sans entrainement.
static int predict(const std::string& modelPath, const std::string& csvPath, bool color)
{
    try
    {
        Network           net      = model::load(modelPath);
        const Dataset     data     = loadCsv(csvPath);
        const std::size_t expected = net.sizes().front();
        if (data.X.front().size() != expected)
            throw std::runtime_error(csvPath + " has " + std::to_string(data.X.front().size())
                                     + " features, the model expects " + std::to_string(expected));
        display::Printer out(std::cout, color, 0);
        std::cout << "model  : " << modelPath << "\ndata   : " << csvPath << '\n';
        out.shape("x_test", data.X.size(), expected, data.y);
        out.evaluation(evaluate(net, data), data.X.size());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}

// Ctrl-C, ou fenetre de plot.py fermee (SIGPIPE) : on finit l'epoch en cours, puis on enregistre le modele.
static volatile std::sig_atomic_t g_signal = 0;
static void onSignal(int signal) { g_signal = signal; }

int main(int argc, char** argv)
{
    argparse::ArgumentParser program("mlp");
    program.add_argument("training")
        .help("CSV d'entrainement produit par scripts/preprocess.py (label, puis les features)");
    program.add_argument("-e", "--epochs")
        .help("nombre d'epochs (0 = sans limite, Ctrl-C pour arreter)")
        .default_value(100)
        .scan<'i', int>();
    program.add_argument("--validation")
        .help("CSV de validation (meme format) : ajoute val_loss et val_acc");
    program.add_argument("-l", "--layer")
        .help("neurones de chaque couche cachee, ex. --layer 24 24 24 (une valeur par couche)")
        .nargs(argparse::nargs_pattern::at_least_one)
        .default_value(std::vector<int>{24, 24})
        .scan<'i', int>();
    program.add_argument("-s", "--seed")
        .help("graine de l'initialisation des poids (meme graine -> meme run) ; aleatoire si absente")
        .scan<'i', int>();
    program.add_argument("--history")
        .help("dossier ou enregistrer l'historique du run (un CSV par entrainement)")
        .default_value(std::string("output/history"));
    program.add_argument("--no-history")
        .help("n'enregistre pas l'historique")
        .flag();
    program.add_argument("--models")
        .help("dossier ou enregistrer le modele entraine")
        .default_value(std::string("output/models"));
    program.add_argument("--no-model")
        .help("n'enregistre pas le modele")
        .flag();
    program.add_argument("-p", "--predict")
        .help("recharge ce modele et le mesure sur le CSV donne, sans entrainement");
    program.add_argument("--color")
        .help("force les couleurs (par defaut : seulement si la sortie est un terminal)")
        .flag();

    try
    {
        program.parse_args(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::cerr << "error: " << e.what() << '\n' << program;
        return 1;
    }
    // couleurs : forcees par --color, sinon seulement vers un terminal (et pas si NO_COLOR est defini)
    const bool color = program.get<bool>("--color")
                    || (isatty(STDOUT_FILENO) && std::getenv("NO_COLOR") == nullptr);
    if (auto path = program.present("--predict"))
        return predict(*path, program.get<std::string>("training"), color);

    const int epochs = program.get<int>("--epochs");
    if (epochs < 0)
    {
        std::cerr << "error: --epochs can't be negative\n";
        return 1;
    }
    std::vector<std::size_t> hidden;    // taille de chaque couche cachee
    for (int n : program.get<std::vector<int>>("--layer"))
    {
        if (n <= 0)
        {
            std::cerr << "error: --layer sizes must be positive\n";
            return 1;
        }
        hidden.push_back(static_cast<std::size_t>(n));
    }

    Dataset                train;
    std::optional<Dataset> val;     // vide si --validation n'est pas donne
    try
    {
        train = loadCsv(program.get<std::string>("training"));
        if (auto path = program.present("--validation"))
            val = loadCsv(*path);
    }
    catch (const std::exception& e)
    {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    // loadCsv garantit que toutes les lignes ont le meme nombre de colonnes :
    // la premiere suffit pour connaitre le nombre de features.
    const std::size_t nFeatures = train.X.front().size();
    const std::size_t nClasses  = 2;    // B, M
    if (val && val->X.front().size() != nFeatures)
    {
        std::cerr << "error: validation has " << val->X.front().size()
                  << " features, training has " << nFeatures << '\n';
        return 1;
    }
    display::Printer out(std::cout, color, epochs);
    out.shape("x_train", train.X.size(), nFeatures, train.y);
    if (val)
        out.shape("x_valid", val->X.size(), nFeatures, val->y);

    // graine : celle de --seed, sinon tiree au hasard ; affichee et archivee pour rejouer le run
    std::optional<int> seedArg = program.present<int>("--seed");
    if (seedArg && *seedArg < 0)
    {
        std::cerr << "error: --seed can't be negative\n";
        return 1;
    }
    const unsigned           seed = seedArg ? static_cast<unsigned>(*seedArg)
                                            : std::random_device{}() % 2147483648u;   // tient dans un int
    std::mt19937             rng(seed);
    const double             eta = 0.01;
    Network                  net(nFeatures, hidden, nClasses, rng);
    out.network(nFeatures, hidden, nClasses, eta, seed);

    std::optional<History> history;
    if (!program.get<bool>("--no-history"))
    {
        history.emplace(program.get<std::string>("--history"), History::Config{
            program.get<std::string>("training"), program.present("--validation"),
            train.X.size(), val ? std::optional<std::size_t>(val->X.size()) : std::nullopt,
            nFeatures, hidden, nClasses, eta, epochs, seed});
        if (!history->ok())
        {
            std::cerr << "warning: can't write history in " << program.get<std::string>("--history") << '\n';
            history.reset();
        }
    }

    for (int signal : {SIGINT, SIGTERM, SIGPIPE})
        std::signal(signal, onSignal);

    Metrics last{};
    long    done = 0;       // epochs terminees
    for (long epoch = 1; !g_signal && (epochs == 0 || epoch <= epochs); ++epoch)
    {
        double      loss    = 0.0;
        std::size_t correct = 0;
        for (std::size_t i = 0; i < train.X.size(); i++)
        {
            std::vector<double> out = net.forward(train.X[i]);
            loss += CrossEntropy::apply(out, train.y[i]);  // on cumule avant le backward
            correct += isCorrect(out, train.y[i]);
            net.backward(out, train.y[i]);
        }
        net.update(eta / train.X.size());                  // gradients additionnes sur l'epoch -> moyenne

        last = {loss / train.X.size(), static_cast<double>(correct) / train.X.size()};
        std::optional<Metrics> v;
        if (val)    // apres l'update : on mesure le reseau tel qu'il sort de cette epoch
            v = evaluate(net, *val);
        out.epoch(epoch, last, v);
        if (history)
            history->epoch(epoch, last, v);
        done = epoch;
    }
    out.summary(last);
    if (history)
        out.saved("history", history->path());
    if (!program.get<bool>("--no-model") && done > 0)
    {
        // meme nom que l'historique, pour retrouver l'un a partir de l'autre
        const std::string stem = history ? std::filesystem::path(history->path()).stem().string()
                                         : model::defaultStem(hidden);
        try
        {
            const auto path = model::freePath(program.get<std::string>("--models"), stem);
            model::save(path, net, {program.get<std::string>("training"), program.present("--validation"),
                                    eta, done, seed});
            out.saved("model", path.string());
        }
        catch (const std::exception& e)
        {
            std::cerr << "error: model not saved: " << e.what() << '\n';
            return 1;
        }
    }
    return g_signal ? 128 + g_signal : 0;
}
