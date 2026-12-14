# Multilayer Perceptron

Réseau de neurones (perceptron multicouche) qui classe une tumeur comme **bénigne** (`B`) ou **maligne** (`M`) à partir de 30 caractéristiques (`data/data.csv`).

## Architecture

![Architecture du MLP](mlp_architecture.png)

- **Entrée** : 30 features
- **Couches cachées** : 2 × 24 neurones, activation sigmoïde
- **Sortie** : 2 neurones, activation softmax → `P(Bénin)` et `P(Malin)`, dont la somme vaut 1
- **Initialisation des poids** : Xavier (Glorot), biais à 0
