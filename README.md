# Multilayer Perceptron

Réseau de neurones (perceptron multicouche) qui classe une tumeur comme **bénigne** (`B`) ou **maligne** (`M`) à partir de 30 caractéristiques (`data/data.csv`).

## Architecture

![Architecture du MLP](docs/images/mlp_architecture.png)

- **Entrée** : 30 features
- **Couches cachées** : 2 × 24 neurones, activation sigmoïde
- **Sortie** : 2 neurones, activation softmax → `P(Bénin)` et `P(Malin)`, dont la somme vaut 1
- **Initialisation des poids** : Xavier (Glorot), biais à 0

### Pourquoi des couches cachées ?

![Frontières de décision selon le nombre de couches cachées et d'epochs](docs/images/niveaux_entrainement.png)

Trois réseaux entraînés sur des données **simulées** à 2 mesures, où une tumeur est maligne si une seule des deux mesures est élevée :

- **0 couche cachée** : la frontière reste une droite, la loss se bloque à 0.69 (hésitation à 50/50), même après 10 000 epochs
- **1 couche cachée** : la frontière se courbe et sépare les deux classes
- **2 couches cachées** : l'apprentissage démarre plus lentement, pour un résultat équivalent sur ce problème simple

L'entraînement améliore donc le réseau, mais seulement dans les limites de son architecture. Les scores affichés sont calculés sur les données d'entraînement.

### Pourquoi plus de couches ralentissent le départ ?

![Écart entre les patients, couche par couche, à six moments de l'entraînement](docs/images/ecrasement_couches_etapes.svg)

Pour classer deux patients, la sortie doit recevoir une **différence** entre eux. Avant l'entraînement, chaque couche réduit cette différence :

- **Petits poids** : Xavier tire ceux de la 2ᵉ couche cachée entre -0.35 et +0.35, ce qui rapproche les valeurs
- **Sigmoïde** : sa pente vaut au maximum 0.25, elle divise donc l'écart au moins par 4

Le réseau donne alors presque la même réponse à tous les patients. L'erreur rétrécit elle aussi en remontant les couches, donc les premières corrections sont petites. L'écart n'est pas perdu : l'entraînement augmente les poids utiles jusqu'à ce qu'il atteigne la sortie, puis la loss chute rapidement.

Commencer avec de grands poids ne réglerait pas le problème : la sigmoïde **saturerait**, et le gradient serait presque nul.

| Couches cachées | Epochs pour une loss < 0.1 |
|---|---|
| 1 | ≈ 350 |
| 2 | ≈ 525 |
| 3 | ≈ 1 400 |

Mesures sur des données **simulées** à 2 mesures (200 points, 8 neurones par couche, $\eta = 0.5$), médiane sur 10 initialisations. L'image montre un réseau encore plus petit : 8 patients, 3 couches cachées de 1 neurone.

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

### Activation des couches cachées (sigmoïde)

Ramène le score $z$ du neurone entre 0 et 1, et rend le réseau non linéaire.

$$
z = \sum_i w_i \, a_i + b \qquad a = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Sa dérivée, utilisée pendant la rétropropagation :

$$
\sigma'(z) = \sigma(z) \, (1 - \sigma(z))
$$

- $a_i$ : entrées du neurone, $w_i$ : poids, $b$ : biais
- $a$ : sortie du neurone
- $\sigma$ désigne ici la sigmoïde, et non l'écart-type du z-score
- $\sigma'(z)$ vaut au maximum 0.25 (en $z = 0$) et tend vers 0 quand $|z|$ est grand : le neurone **sature** et n'apprend presque plus

### Activation de la sortie (softmax)

Transforme les scores $z_k$ de la couche de sortie en probabilités : toutes positives, et de somme 1.

$$
p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}
$$

- $z_k$ : score du neurone de sortie de la classe $k$
- $p_k$ : probabilité prédite pour la classe $k$
- Contrairement à la sigmoïde, chaque sortie dépend de **tous** les scores de la couche

Seuls les écarts entre les scores comptent. On peut donc soustraire le plus grand score à tous les autres sans changer le résultat, ce qui évite un dépassement (`std::exp(1000)` vaut `inf`) :

$$
p_k = \frac{e^{z_k - \max(z)}}{\sum_j e^{z_j - \max(z)}}
$$

Sa dérivée dépend du score que l'on fait varier :

$$
\frac{\partial p_i}{\partial z_j} =
\begin{cases}
p_i \, (1 - p_i) & \text{si } i = j \\
-p_i \, p_j & \text{si } i \neq j
\end{cases}
$$

Elle n'est pas calculée séparément dans le code : combinée à la log loss, elle se simplifie (voir ci-dessous).

### Fonction de perte (log loss)

Mesure l'écart entre les probabilités prédites et la vraie classe. Elle se calcule uniquement à la sortie du réseau, en moyenne sur les $N$ exemples.

$$
L = -\frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{2} y_{n,k} \, \log(p_{n,k})
$$

- $y_{n,k}$ : 1 si l'exemple $n$ appartient à la classe $k$, 0 sinon
- $p_{n,k}$ : probabilité prédite par softmax pour la classe $k$

Avec deux classes, elle s'écrit aussi sous sa forme binaire (**binary cross-entropy**), strictement équivalente :

$$
L = -\frac{1}{N} \sum_{n=1}^{N} \Big[ y_n \, \log(p_n) + (1 - y_n) \, \log(1 - p_n) \Big]
$$

- $y_n$ : 1 si la tumeur $n$ est maligne, 0 si elle est bénigne
- $p_n$ : probabilité prédite $P(\text{Malin})$, donc $1 - p_n = P(\text{Bénin})$

Pour un seul exemple, il ne reste que la probabilité $p_c$ donnée à la bonne classe : $L = -\log(p_c)$. Une erreur commise avec assurance coûte donc très cher :

| $p_c$ | Loss |
|---|---|
| 0.99 | 0.01 |
| 0.50 | 0.69 |
| 0.01 | 4.61 |

Combinée à softmax, sa dérivée par rapport aux scores $z_k$ de la couche de sortie se simplifie (pour un exemple). C'est le point de départ de la rétropropagation :

$$
\frac{\partial L}{\partial z_k} = p_k - y_k
$$

## Todo

- [x] Implémenter Xavier
- [x] Implémenter la fonction d'activation
- [X] Implémenter la loss
- [X] Implémenter le calcul de la dérivée
- [X] Implementer softmax
- [x] Implementer la backpropagation
- [ ] Implementer les plots
