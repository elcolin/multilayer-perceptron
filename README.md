# Multilayer Perceptron

Réseau de neurones (perceptron multicouche) qui classe une tumeur comme **bénigne** (`B`) ou **maligne** (`M`) à partir de 30 caractéristiques (`data/data.csv`).

## Architecture

![Architecture du MLP](mlp_architecture.png)

- **Entrée** : 30 features
- **Couches cachées** : 2 × 24 neurones, activation sigmoïde
- **Sortie** : 2 neurones, activation softmax → `P(Bénin)` et `P(Malin)`, dont la somme vaut 1
- **Initialisation des poids** : Xavier (Glorot), biais à 0

## Formules

### Normalisation des entrées (z-score)

Met les 30 features à la même échelle : moyenne de 0 et variance de 1.

$$
x' = \frac{x - \mu}{\sigma}
$$

- $x$ : valeur brute, $x'$ : valeur normalisée
- $\mu$ et $\sigma$ : moyenne et écart-type de la feature, calculés **par colonne** et **uniquement sur les données d'entraînement**, puis réutilisés pour la validation et la prédiction

### Initialisation des poids (Xavier / Glorot)

Garde la variance du signal à peu près stable d'une couche à l'autre.

$$
\text{Var}(w) = \frac{2}{n_{in} + n_{out}}
$$

Avec un tirage uniforme, chaque poids est tiré au hasard entre $-a$ et $+a$ :

$$
w \sim \mathcal{U}(-a, +a) \quad \text{avec} \quad a = \sqrt{\frac{6}{n_{in} + n_{out}}}
$$

- $n_{in}$ : nombre d'entrées de la couche
- $n_{out}$ : nombre de neurones de la couche

## Todo

- [ ] Implémenter Xavier
- [ ] Implémenter la fonction d'activation
- [ ] Implémenter la loss
- [ ] Implémenter le calcul de la dérivée
- [ ] Se renseigner sur le nombre de neurones : comment le choisir ?
