#pragma once

// Mesures d'un reseau sur un jeu de donnees, a la fin d'une epoch.
struct Metrics
{
    double loss;        // entropie croisee moyenne
    double accuracy;    // part d'exemples bien classes, entre 0 et 1
};
