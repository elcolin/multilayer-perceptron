import pandas as pd
import numpy as np
import argparse
import sys
import math
import random
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # racine du projet

def load_dataset(path: Path) -> pd.DataFrame:
    """Lit le CSV brut (sans en-tete) et le renvoie sous forme de DataFrame."""
    df = pd.read_csv(path, header=None)
    df[1].isin(["M", "B"]).all()
    return df

def check_numeric_features(df: pd.DataFrame) -> None:
    """Verifie que les colonnes de mesures (2 a la fin) sont numeriques."""
    for col in df.columns[2:]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"column {col} is not numeric (dtype: {df[col].dtype})")

def fit_scaler(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute the mean and standard deviation of each column (feature).
    Call this on the training set only, then reuse mean and std
    for the validation set.
    """
    values = df.to_numpy()
    mean = np.mean(values, axis=0) # axis = 0 means mean per column
    std = np.std(values, axis=0)
    std[std == 0] = 1.0
    return mean, std

def transform(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> pd.DataFrame:
    """Apply the z-score: (x - mean) / std."""
    return (df - mean) / std

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Retire l'identifiant, convertit le label M/B en 1/0 et le place en premiere colonne."""
    if (not isinstance(df, pd.DataFrame)):
        raise TypeError
    if (len(df) == 0):
        raise pd.errors.EmptyDataError
    df = df.drop(columns=0)
    df[1] = df[1].map({"M": 1, "B": 0})
    return df


def shuffle(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Melange les lignes de facon reproductible (meme seed -> meme ordre).

    A faire avant split : data.csv n'est pas range au hasard, sans melange la
    validation n'a pas la meme proportion de B et de M que l'entrainement.
    """
    if (not isinstance(df, pd.DataFrame)):
        raise TypeError
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def split(df: pd.DataFrame, train_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separe le DataFrame en (train, valid) selon train_ratio."""
    if len(df) == 0:
        raise pd.errors.EmptyDataError
    if (not isinstance(df, pd.DataFrame)):
        raise TypeError
    idx = len(df) * train_ratio
    idx = math.floor(idx)
    return(df[:idx:], df[idx::])


def save(df: pd.DataFrame, path: Path) -> None:
    """Ecrit le DataFrame en CSV numerique, sans en-tete ni index."""
    if (len(df) == 0):
        raise pd.errors.EmptyDataError
    if (not isinstance(df, pd.DataFrame)):
            raise TypeError
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, header=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="...")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "output/datasets",
                        help="dossier parent : chaque decoupage va dans un sous-dossier date")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, help="graine du melange (meme graine -> meme decoupage) ; "
                        "aleatoire si absente")
    args = parser.parse_args()
    try:
        df = load_dataset(args.dataset)
        df = clean(df)
        seed = args.seed if args.seed is not None else random.randrange(2**31)
        df = shuffle(df, seed)
        tf, vf = split(df, args.train_ratio)
        tmean, tstd = fit_scaler(tf.iloc[:, 1:])
        tf = pd.concat([tf.iloc[:, :1], transform(tf.iloc[:, 1:], tmean, tstd)], axis=1)
        vf = pd.concat([vf.iloc[:, :1], transform(vf.iloc[:, 1:], tmean, tstd)], axis=1)
        # output/datasets/<date>/training.csv + validation.csv : les deux fichiers restent ensemble
        folder = args.output / datetime.now().strftime("%Y%m%d-%H%M%S")
        for i in range(2, 100):                 # deux decoupages dans la meme seconde
            if not folder.exists():
                break
            folder = folder.with_name(f"{folder.name.split('_')[0]}_{i}")
        save(tf, folder / "training.csv")
        save(vf, folder / "validation.csv")
        # la graine permet de refaire exactement ce decoupage : --seed <graine>
        (folder / "seed.txt").write_text(f"{seed}\n")
        print(f"seed {seed} -> {folder}/ (training.csv, validation.csv)")

    except FileNotFoundError as e:
        print(f"error: file not found: {e.filename}", file=sys.stderr)
        sys.exit(1)
    except PermissionError as e:
        print(f"error: permission denied: {e.filename}", file=sys.stderr)
        sys.exit(1)
    except pd.errors.EmptyDataError as e:
        print(f"error: {args.dataset}: file is empty", file=sys.stderr)
        sys.exit(1)
    except UnicodeDecodeError as e:
        print(f"error: fichier incompatible", file=sys.stderr)


if __name__ == "__main__":
    main()
