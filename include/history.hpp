#pragma once

#include "metrics.hpp"

#include <cstddef>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <string>
#include <vector>

// Historique d'un entrainement : un CSV par run dans un dossier (output/history par defaut).
//
//     # date : 2026-12-26 14:02:11
//     # training : output/datasets/20261226-140215/training.csv
//     # x_train shape : (455, 30)
//     # network : 30 → 24 → 24 → 2
//     # eta : 0.01
//     # epochs : 100
//     # seed : 42
//     epoch,train_loss,train_accuracy,val_loss,val_accuracy
//     1,0.778700,0.362637,0.751600,0.412281
//
// Chaque ligne est ecrite des la fin de l'epoch : un run interrompu (Ctrl-C) garde ses mesures.
// scripts/plot.py relit ces fichiers, seuls ou a plusieurs pour comparer des modeles.
class History
{
    private:
        std::ofstream _file;
        std::string   _path;
        bool          _hasVal;

        static std::string now(const char* format)
        {
            std::time_t t = std::time(nullptr);
            char        buf[32];
            std::strftime(buf, sizeof(buf), format, std::localtime(&t));
            return buf;
        }

    public:
        struct Config
        {
            std::string                train;
            std::optional<std::string> validation;
            std::size_t                nTrain;
            std::optional<std::size_t> nVal;
            std::size_t                nFeatures;
            std::vector<std::size_t>   hidden;
            std::size_t                nOut;
            double                     eta;
            long                       epochs;      // 0 = sans limite
            unsigned                   seed;        // graine de l'initialisation des poids
        };

        // N'echoue jamais : si le fichier ne peut pas etre cree, ok() renvoie false
        // et l'entrainement continue sans historique.
        History(const std::filesystem::path& dir, const Config& c) : _hasVal(c.validation.has_value())
        {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            if (ec)
                return;

            // 20261226-140211_24-24.csv ; _r2, _r3... si deux runs tombent dans la meme seconde
            std::string layers;
            for (std::size_t n : c.hidden)
                layers += (layers.empty() ? "" : "-") + std::to_string(n);
            const std::string stem = now("%Y%m%d-%H%M%S") + "_" + layers;
            std::filesystem::path path = dir / (stem + ".csv");
            for (int i = 2; std::filesystem::exists(path); ++i)
                path = dir / (stem + "_r" + std::to_string(i) + ".csv");

            _file.open(path);
            if (!_file)
                return;
            _path = path.string();

            std::string network = std::to_string(c.nFeatures);
            for (std::size_t n : c.hidden)
                network += " → " + std::to_string(n);
            network += " → " + std::to_string(c.nOut);

            _file << "# date : " << now("%Y-%m-%d %H:%M:%S") << '\n'
                  << "# training : " << c.train << '\n';
            if (c.validation)
                _file << "# validation : " << *c.validation << '\n';
            _file << "# x_train shape : (" << c.nTrain << ", " << c.nFeatures << ")\n";
            if (c.nVal)
                _file << "# x_valid shape : (" << *c.nVal << ", " << c.nFeatures << ")\n";
            _file << "# network : " << network << '\n'
                  << "# eta : " << c.eta << '\n'
                  << "# epochs : " << c.epochs << '\n'
                  << "# seed : " << c.seed << '\n'
                  << "epoch,train_loss,train_accuracy" << (_hasVal ? ",val_loss,val_accuracy" : "") << '\n';
            _file << std::fixed << std::setprecision(6);
        }

        bool ok() const { return _file.is_open() && _file.good(); }
        const std::string& path() const { return _path; }

        void epoch(long epoch, const Metrics& train, const std::optional<Metrics>& val)
        {
            if (!ok())
                return;
            _file << epoch << ',' << train.loss << ',' << train.accuracy;
            if (_hasVal && val)
                _file << ',' << val->loss << ',' << val->accuracy;
            _file << '\n' << std::flush;
        }
};
