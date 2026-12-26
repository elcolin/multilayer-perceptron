# Multilayer Perceptron

Réseau de neurones (perceptron multicouche) qui classe une tumeur comme **bénigne** (`B`) ou **maligne** (`M`) à partir de 30 caractéristiques (`data/data.csv`).

## Utilisation

### En bref

```bash
make venv                                 # environnement Python (une seule fois)
.venv/bin/python scripts/preprocess.py    # découpe et normalise data/data.csv dans output/datasets/
make train                                # compile, entraîne et affiche les courbes en direct
```

### 1. Préparer les données

```bash
.venv/bin/python scripts/preprocess.py [--dataset data/data.csv] [--output output/datasets] [--train-ratio 0.8] [--seed N]
```

Crée un dossier par découpage, `output/datasets/<date>/`, avec `training.csv`, `validation.csv` et `seed.txt`
(label en première colonne, puis les 30 features normalisées en z-score avec la moyenne et l'écart type
du jeu d'entraînement). Les lignes sont mélangées avant le découpage : sans `--seed`, la graine est tirée
au hasard et affichée, pour pouvoir refaire le même découpage.

### 2. Entraîner

Le plus simple, avec `make` :

| Commande | Effet |
|---|---|
| `make train` | entraîne 100 epochs sur les derniers CSV de `output/`, affiche les epochs dans le terminal et les courbes en direct |
| `make train EPOCHS=500` | choisit le nombre d'epochs |
| `make train EPOCHS=0` | sans limite : fermer la fenêtre (ou Ctrl-C) pour arrêter |
| `make train LAYERS="32 16 8"` | couches cachées : une valeur par couche (défaut : `24 24`) |
| `make train SEED=42` | graine de l'initialisation des poids (défaut : aléatoire ; la graine tirée est affichée et archivée) |
| `make train LIVE=0` | sans la fenêtre des courbes : les epochs s'affichent dans le terminal, `make plot` montre les courbes ensuite |
| `make train DATA=output/datasets/<date>` | un autre découpage que le plus récent (ou `TRAIN=... VALID=...`) |

La sortie de `make train` est aussi enregistrée dans `output/metrics.csv`, que l'on peut revoir ensuite :

| Commande | Effet |
|---|---|
| `make plot` | image fixe du dernier entraînement |
| `make replay` | rejoue le dernier entraînement en animation |
| `make replay SAVE=entrainement.mp4` | exporte l'animation (`.mp4` ou `.gif`, environ 1 min de rendu) |

### Réutiliser un modèle entraîné

À la fin de l'entraînement, les poids de la dernière epoch sont enregistrés dans `output/models/<date>_<couches>.txt`
(même nom que l'historique du run), y compris si l'entraînement est interrompu (Ctrl-C ou fenêtre fermée).

| Commande | Effet |
|---|---|
| `make predict` | recharge le dernier modèle et le mesure sur le jeu de validation de son découpage |
| `make predict MODEL=output/models/a.txt` | un modèle précis |
| `make predict TEST=test.csv` | d'autres données : même format, normalisées avec la moyenne et l'écart type de l'entraînement |

Un autre découpage de `data.csv` n'est pas un test valable : il contient des exemples déjà vus à l'entraînement.

### Historique et comparaison de modèles

Chaque entraînement est archivé dans `output/history/<date>_<couches>.csv` : la configuration
(fichiers, architecture, `eta`, nombre d'epochs) en commentaires, puis les métriques de chaque epoch.
Les lignes sont écrites au fil de l'eau, donc un run interrompu (Ctrl-C) garde ses mesures.

| Commande | Effet |
|---|---|
| `make history` | tableau de tous les runs : nombre de couches cachées, neurones par couche, `eta`, epochs, meilleur coût, accuracy finale |
| `make history SORT=loss` | du meilleur au moins bon |
| `make compare` | superpose les courbes des 4 derniers runs (`N=6` pour en prendre plus, 8 au maximum) |
| `make compare RUNS="output/history/a.csv output/history/b.csv"` | compare des runs précis |
| `make compare SAVE=comparaison.png` | enregistre l'image |

Sur le graphique de comparaison, chaque run a sa couleur : trait plein pour la validation, pointillés
pour l'entraînement. Un tableau en haut récapitule les runs (dont le nombre de couches
cachées et les neurones de chacune) et marque le meilleur (plus faible coût de validation).

Dans la fenêtre, l'interrupteur à gauche de chaque run masque ou réaffiche ses courbes (validation et
entraînement) ; les axes s'ajustent aux courbes visibles. Une image enregistrée avec `SAVE` les montre toutes.

#### Regarder une zone de près

Dans les fenêtres de `make train`, `make plot` et `make compare` :

| Geste | Effet |
|---|---|
| molette | resserre ou élargit les epochs autour du curseur, sur les deux graphiques ; l'échelle verticale s'ajuste aux courbes visibles |
| cliquer-glisser | déplace la vue zoomée ; l'autre graphique suit les mêmes epochs |
| survol | valeurs exactes à cette epoch, et écart validation − entraînement |
| double-clic | revient à la vue entière |
| loupe de la barre d'outils | cadre une zone précise |

Pour repérer un surapprentissage : zoomer autour du minimum du coût de validation. S'il remonte durablement
pendant que l'entraînement continue de baisser (l'écart grandit), le réseau surapprend.

Exemple pour comparer des architectures :

```bash
make train LAYERS="8" EPOCHS=1500
make train LAYERS="24 24" EPOCHS=1500
make train LAYERS="32 16 8" EPOCHS=1500
make compare N=3
```

À la main :

```bash
make
./mlp <training.csv> [--validation <validation.csv>] [-e | --epochs N] [-l | --layer N ...]
```

| Option | Défaut | Effet |
|---|---|---|
| `<training.csv>` | — | CSV d'entraînement ; le nombre de features est lu dans le fichier |
| `--validation` | aucun | CSV de validation ; ajoute `val_loss` et `val_acc` à chaque epoch |
| `-e`, `--epochs` | 100 | nombre d'epochs, `0` = sans limite |
| `-l`, `--layer` | `24 24` | neurones de chaque couche cachée, une valeur par couche : `--layer 32 16 8` ; à placer après le fichier d'entraînement |
| `-s`, `--seed` | aléatoire | graine de l'initialisation des poids : même graine, même run |
| `--history DIR` | `output/history` | dossier où archiver le run |
| `--no-history` | | n'archive pas le run |
| `--models DIR` | `output/models` | dossier où enregistrer le modèle |
| `--no-model` | | n'enregistre pas le modèle |
| `-p`, `--predict MODELE` | | recharge ce modèle et le mesure sur le CSV donné, sans entraînement |
| `--color` | auto | force les couleurs même hors d'un terminal |

Sortie :

```
x_train shape : (455, 30)   B 290 · M 165
x_valid shape : (114, 30)   B 67 · M 47
network       : 30 → 24 → 24 → 2   sigmoid · softmax · eta 0.0100

epoch 001/100 - loss: 0.7787 - acc: 0.3626 - val_loss: 0.7516 - val_acc: 0.4123
...
epoch 100/100 - loss: 0.6176 - acc: 0.6374 - val_loss: 0.6456 - val_acc: 0.5877

✔ best val_loss 0.6456 at epoch 100  (val_acc 58.77 %)
```

Dans un terminal, la sortie est en couleur : `val_loss` passe en vert quand elle bat son record
et en jaune quand elle remonte. `--color` force les couleurs (utilisé par `make train`, dont la sortie
passe par un pipe), et la variable `NO_COLOR` les désactive.

### 3. Visualiser

`scripts/plot.py` lit la sortie de `./mlp` (fichier, ou entrée standard avec `-`) et trace la loss
et l'[accuracy](#accuracy) (`acc`) d'entraînement et de validation.

```bash
# en direct, pendant l'entraînement
./mlp <training.csv> --validation <validation.csv> | .venv/bin/python scripts/plot.py - --live

# plusieurs fichiers : comparaison des runs sur les mêmes graphiques
.venv/bin/python scripts/plot.py output/history/<run1>.csv output/history/<run2>.csv

# après coup, depuis un fichier
./mlp <training.csv> --validation <validation.csv> > output/metrics.csv
make plot                                                  # lit output/metrics.csv
.venv/bin/python scripts/plot.py output/metrics.csv --save courbes.png

# en animation : rejoue l'entraînement, à l'écran ou exporté (environ 1 min de rendu)
.venv/bin/python scripts/plot.py output/metrics.csv --animate
.venv/bin/python scripts/plot.py output/metrics.csv --animate --save entrainement.gif
```

| Option | Effet |
|---|---|
| `-` | lit l'entrée standard au lieu d'un fichier |
| `--live` | redessine à chaque epoch (avec `-` uniquement) |
| `--refresh S` | intervalle de rafraîchissement en mode live (0.2 s par défaut) |
| `--save fichier.png` | enregistre l'image au lieu d'ouvrir une fenêtre |
| `--theme light` | thème clair (sombre par défaut) |
| `--animate` | rejoue un entraînement terminé en animation ; avec `--save x.gif` ou `x.mp4`, l'exporte |
| `--duration S`, `--fps N` | durée (6 s) et images par seconde (24) de l'animation |

### Tests

```bash
make test        # C++ (doctest) + Python (pytest)
make test_cpp
make test_py
./mlp_tests -tc="Layer backward"    # un seul test C++ (après make test_cpp)
```

### Nettoyage

```bash
make clean       # objets
make fclean      # objets + binaires
make vclean      # environnement Python
```

## Architecture

![Architecture du MLP](docs/images/mlp_architecture.png)

- **Entrée** : 30 features
- **Couches cachées** : 2 × 24 neurones par défaut (réglable avec `--layer`), activation sigmoïde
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

### Accuracy

Part des tumeurs bien classées, entre 0 et 1. Elle sert à suivre l'entraînement (`acc` et `val_acc`), mais le réseau ne l'optimise pas directement : il minimise la loss.

$$
\text{accuracy} = \frac{\text{nombre de tumeurs bien classées}}{\text{nombre total de tumeurs}} = \frac{VP + VN}{VP + VN + FP + FN}
$$

La classe prédite est celle qui a la plus grande probabilité, donc « malin » si $P(\text{Malin}) > 0.5$.

| | Prédit malin | Prédit bénin |
|---|---|---|
| **Vraiment malin** | $VP$ (vrai positif) | $FN$ (faux négatif) |
| **Vraiment bénin** | $FP$ (faux positif) | $VN$ (vrai négatif) |

À ne pas confondre avec la **precision**, $\frac{VP}{VP + FP}$ : la part de vrais malins parmi les tumeurs prédites malignes. Elle n'est pas calculée ici.

L'accuracy se compare toujours à la proportion des classes : avec 67 bénins sur 114 tumeurs de validation, un réseau qui répond toujours « bénin » obtient déjà $\frac{67}{114} \approx 0.588$.

## Todo

- [x] Implémenter Xavier
- [x] Implémenter la fonction d'activation
- [X] Implémenter la loss
- [X] Implémenter le calcul de la dérivée
- [X] Implementer softmax
- [x] Implementer la backpropagation
- [ ] Implementer les plots
