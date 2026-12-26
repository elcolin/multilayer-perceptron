#pragma once

#include "metrics.hpp"

#include <cstddef>
#include <iomanip>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

// Mise en forme de la sortie terminal de ./mlp.
// Les lignes d'epoch gardent le format du sujet :
//     epoch 01/70 - loss: 0.6882 - acc: 0.6100 - val_loss: 0.6788 - val_acc: 0.5800
// les couleurs (codes ANSI) ne sont ajoutees que si color vaut true.
namespace display
{
    class Printer
    {
        private:
            std::ostream& _out;
            const bool    _color;
            const long    _total;       // 0 = sans limite
            std::optional<double> _bestVal;
            long          _bestEpoch = 0;
            Metrics       _bestMetrics{};
            std::optional<double> _prevVal;

            std::string paint(const char* code, const std::string& s) const
            {
                return _color ? "\033[" + std::string(code) + "m" + s + "\033[0m" : s;
            }
            std::string dim(const std::string& s) const    { return paint("2", s); }
            std::string bold(const std::string& s) const   { return paint("1", s); }
            std::string green(const std::string& s) const  { return paint("32", s); }
            std::string yellow(const std::string& s) const { return paint("33", s); }
            std::string cyan(const std::string& s) const   { return paint("36", s); }

            static std::string fixed(double v, int precision = 4)
            {
                std::ostringstream ss;
                ss << std::fixed << std::setprecision(precision) << v;
                return ss.str();
            }
            std::string field(const std::string& key, const std::string& value) const
            {
                return dim(" - ") + dim(key + ":") + " " + value;
            }

        public:
            Printer(std::ostream& out, bool color, long total) : _out(out), _color(color), _total(total) {}

            // x_train shape : (455, 30)   B 290 · M 165
            void shape(const std::string& name, std::size_t rows, std::size_t cols, const std::vector<int>& labels)
            {
                std::size_t m = 0;
                for (int y : labels)
                    m += (y == 1);
                _out << name << " shape : " << bold("(" + std::to_string(rows) + ", " + std::to_string(cols) + ")")
                     << "   " << dim("B " + std::to_string(rows - m) + " · M " + std::to_string(m)) << '\n';
            }

            // network       : 30 → 24 → 24 → 2   sigmoid · softmax · eta 0.0100 · seed 42
            void network(std::size_t nIn, const std::vector<std::size_t>& hidden, std::size_t nOut, double eta,
                         unsigned seed)
            {
                std::string layers = std::to_string(nIn);
                for (std::size_t n : hidden)
                    layers += " → " + std::to_string(n);
                layers += " → " + std::to_string(nOut);
                _out << "network       : " << bold(layers) << "   "
                     << dim("sigmoid · softmax · eta " + fixed(eta, 4) + " · seed " + std::to_string(seed))
                     << "\n\n";
            }

            // Une ligne par epoch. val_loss en vert quand elle bat son record, en jaune quand elle remonte.
            void epoch(long epoch, const Metrics& train, const std::optional<Metrics>& val)
            {
                std::ostringstream num;
                const int width = _total ? static_cast<int>(std::to_string(_total).size()) : 0;
                num << std::setw(width) << std::setfill('0') << epoch;
                std::string line = cyan("epoch") + " " + num.str() + (_total ? dim("/" + std::to_string(_total)) : "");

                line += field("loss", fixed(train.loss)) + field("acc", fixed(train.accuracy));
                if (val)
                {
                    std::string valLoss = fixed(val->loss);
                    if (!_bestVal || val->loss < *_bestVal)
                    {
                        _bestVal = val->loss;
                        _bestEpoch = epoch;
                        _bestMetrics = *val;
                        valLoss = green(valLoss);
                    }
                    else if (_prevVal && val->loss > *_prevVal)
                        valLoss = yellow(valLoss);
                    _prevVal = val->loss;
                    line += field("val_loss", valLoss) + field("val_acc", fixed(val->accuracy));
                }
                // std::endl vide le buffer : sans lui, dans un pipe, les lignes arrivent
                // par paquets de 4 Ko et l'affichage live de plot.py saccade
                _out << line << std::endl;
            }

            // Chemin d'un fichier enregistre (historique, modele), en gris sous le resume.
            void saved(const std::string& what, const std::string& path)
            {
                _out << dim("  " + what + " saved to " + path) << '\n';
            }

            // Resultat d'un modele recharge : ✔ loss 0.4178 - acc 88.60 %  (101/114)
            void evaluation(const Metrics& m, std::size_t total)
            {
                const auto correct = static_cast<std::size_t>(m.accuracy * total + 0.5);
                _out << green("✔") << " loss " << bold(fixed(m.loss)) << dim(" - ") << "acc "
                     << bold(fixed(m.accuracy * 100, 2) + " %")
                     << dim("  (" + std::to_string(correct) + "/" + std::to_string(total) + ")") << '\n';
            }

            // Resume final : la meilleure epoch en validation.
            void summary(const Metrics& lastTrain)
            {
                _out << '\n';
                if (_bestVal)
                    _out << green("✔") << " best val_loss " << bold(fixed(*_bestVal)) << " at epoch "
                         << bold(std::to_string(_bestEpoch)) << dim("  (val_acc " + fixed(_bestMetrics.accuracy * 100, 2) + " %)")
                         << '\n';
                else
                    _out << green("✔") << " final loss " << bold(fixed(lastTrain.loss))
                         << dim("  (acc " + fixed(lastTrain.accuracy * 100, 2) + " %)") << '\n';
            }
    };
}
