#pragma once

#include "nn/network.hpp"

#include <cstddef>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Modele entraine, dans un fichier texte :
//
//     mlp-model 1
//     # training : output/datasets/20261226-140218/training.csv
//     # validation : output/datasets/20261226-140218/validation.csv
//     # eta : 0.01
//     # epochs : 500
//     # seed : 42
//     layers 30 24 24 2
//     <biais> <poids 1> ... <poids 30>      une ligne par neurone, de la 1re couche cachee a la sortie
//
// Les lignes # sont informatives. make predict y lit la validation : elle seule va avec ce modele, un
// autre decoupage contiendrait des exemples deja vus a l'entrainement.
namespace model
{
    struct Info
    {
        std::string                train;
        std::optional<std::string> validation;
        double                     eta;
        long                       epochs;      // epochs vraiment faites
        unsigned                   seed;
    };

    // dir/<stem>.txt ; _r2, _r3... si le fichier existe deja
    inline std::filesystem::path freePath(const std::filesystem::path& dir, const std::string& stem)
    {
        std::filesystem::path path = dir / (stem + ".txt");
        for (int i = 2; std::filesystem::exists(path); ++i)
            path = dir / (stem + "_r" + std::to_string(i) + ".txt");
        return path;
    }

    // 20261226-140211_24-24 : le meme nom que l'historique, pour un run sans historique
    inline std::string defaultStem(const std::vector<std::size_t>& hidden)
    {
        const std::time_t t = std::time(nullptr);
        char              buf[32];
        std::strftime(buf, sizeof(buf), "%Y%m%d-%H%M%S", std::localtime(&t));
        std::string layers;
        for (std::size_t n : hidden)
            layers += (layers.empty() ? "" : "-") + std::to_string(n);
        return std::string(buf) + "_" + layers;
    }

    inline void save(const std::filesystem::path& path, const Network& net, const Info& info)
    {
        if (path.has_parent_path())
            std::filesystem::create_directories(path.parent_path());
        std::ofstream file(path);
        if (!file)
            throw std::runtime_error("cannot write " + path.string());
        file << "mlp-model 1\n"
             << "# training : " << info.train << '\n';
        if (info.validation)
            file << "# validation : " << *info.validation << '\n';
        file << "# eta : " << info.eta << '\n'
             << "# epochs : " << info.epochs << '\n'
             << "# seed : " << info.seed << '\n'
             << "layers";
        for (std::size_t n : net.sizes())
            file << ' ' << n;
        // max_digits10 : assez de chiffres pour relire exactement les memes double
        file << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);
        net.write(file);
        file.close();
        if (!file)
            throw std::runtime_error("cannot write " + path.string());
    }

    inline Network load(const std::filesystem::path& path)
    {
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("cannot open " + path.string());
        std::string line;
        if (!std::getline(file, line) || line != "mlp-model 1")
            throw std::runtime_error("not a model file: " + path.string());
        while (std::getline(file, line) && !line.empty() && line[0] == '#')
            ;

        std::istringstream       layers(line);
        std::string              key;
        std::vector<std::size_t> sizes;
        layers >> key;
        for (long n; layers >> n;)
        {
            if (n <= 0)
                throw std::runtime_error("invalid layers in " + path.string());
            sizes.push_back(static_cast<std::size_t>(n));
        }
        if (key != "layers" || !layers.eof() || sizes.size() < 2)
            throw std::runtime_error("invalid layers in " + path.string());

        // le tirage initial ne compte pas : read() remplace tous les poids
        std::mt19937 rng(0);
        Network      net(sizes.front(), {sizes.begin() + 1, sizes.end() - 1}, sizes.back(), rng);
        net.read(file);
        if (!file)
            throw std::runtime_error("missing or invalid weights in " + path.string());
        if (file >> key)
            throw std::runtime_error("too many weights in " + path.string());
        return net;
    }
}
