"""Trace les courbes d'apprentissage (cout et precision) a partir des metriques d'entrainement.

Deux formats acceptes, une ligne par epoch :
  - la sortie de ./mlp (les autres lignes sont ignorees) :
        epoch 01/70 - loss: 0.6882 - val_loss: 0.6788
    cles reconnues : loss, val_loss, acc / accuracy, val_acc / val_accuracy
  - un CSV avec en-tete, dont seule la colonne `epoch` est obligatoire :
        epoch,train_loss,val_loss,train_accuracy,val_accuracy
(precision entre 0 et 1)

La source est un fichier ou l'entree standard ("-") :
    ./mlp train.csv | python scripts/plot.py -
    ./mlp train.csv > output/metrics.log && python scripts/plot.py output/metrics.log

Avec --live, la figure se redessine a chaque nouvelle epoch recue sur l'entree standard :
    ./mlp train.csv --epochs 2000 | python scripts/plot.py - --live

Avec --animate, un entrainement termine est rejoue en animation (fenetre, GIF ou MP4) :
    python scripts/plot.py output/metrics.csv --animate --save entrainement.gif

Avec plusieurs fichiers, les courbes des runs sont superposees pour comparer les modeles
(./mlp enregistre chaque run dans output/history/) :
    python scripts/plot.py output/history/*.csv
"""
import argparse
import io
import re
import sys
import threading
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import pandas as pd
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure, SubFigure
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent.parent   # racine du projet
METRICS = ["loss", "accuracy"]
SPLITS = {"train": "Entraînement", "val": "Validation"}

# Deux themes ; les teintes des courbes sont validees pour le daltonisme sur chaque fond.
THEMES = {
    "dark": {
        "bg": "#0e1117", "card": "#171b24", "border": "#232836",
        "text": "#eef0f4", "text2": "#8b93a5", "grid": "#232836", "shade": "#1d2230",
        "train": "#338ced", "val": "#e76624",
    },
    "light": {
        "bg": "#f3f4f6", "card": "#ffffff", "border": "#e5e7eb",
        "text": "#191919", "text2": "#6b7280", "grid": "#eceef1", "shade": "#f4f5f7",
        "train": "#257de0", "val": "#f47230",
    },
}
theme = dict(THEMES["dark"])                      # theme courant, change par --theme

# Comparaison : une couleur par run, toujours dans cet ordre (ordre valide pour le daltonisme).
RUN_COLORS = {
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
}
run_colors = list(RUN_COLORS["dark"])
MAX_RUNS = len(run_colors)

FIG_SIZE = (14, 8.5)
TILES_RATIO = 1.15                                # hauteur rangee de tuiles / rangee de graphiques = 1.15 / 4


def pick_font() -> None:
    """Premiere police sans serif installee parmi une courte liste.

    DejaVu Sans (livree avec matplotlib) reste en secours, glyphe par glyphe, pour ceux
    qui manquent a la premiere (la fleche de l'architecture, par exemple).
    """
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Open Sans", "Noto Sans", "Cantarell"):
        if name in installed:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            return


pick_font()


def read_text(source: str) -> str:
    """Contenu brut du fichier, ou de l'entree standard si source vaut '-'."""
    if source == "-":
        return sys.stdin.read()
    return Path(source).read_text()


EPOCH_LINE = re.compile(r"^epoch\s+(\d+)(?:/(\d+))?\s*-(.*)$")   # epoch 01/70 - loss: ... - ...
LOG_KEYS = {
    "loss": "train_loss", "val_loss": "val_loss",
    "acc": "train_accuracy", "accuracy": "train_accuracy",
    "val_acc": "val_accuracy", "val_accuracy": "val_accuracy",
}


ANSI = re.compile(r"\x1b\[[0-9;]*m")                     # couleurs du terminal
FIELD = re.compile(r"(\w+):\s*([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))")


def parse_log(lines: list[str]) -> pd.DataFrame:
    """Lignes 'epoch N/T - cle: valeur - ...' -> une ligne par epoch."""
    rows = []
    for line in lines:
        match = EPOCH_LINE.match(ANSI.sub("", line).strip())
        if not match:
            continue
        row: dict[str, float] = {"epoch": int(match.group(1))}
        for key, value in FIELD.findall(match.group(3)):
            if key in LOG_KEYS:
                row[LOG_KEYS[key]] = float(value)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_info(text: str) -> dict[str, str]:
    """Contexte affiche par ./mlp avant les epochs : tailles des jeux, architecture, total d'epochs."""
    text = ANSI.sub("", text)
    info: dict[str, str] = {}
    for key in ("x_train", "x_valid"):
        if m := re.search(rf"{key} shape\s*:\s*\((\d+),\s*(\d+)\)", text):
            info[key] = m.group(1)
    if m := re.search(r"network\s*:\s*(\d[\d →]*\d)", text):
        info["network"] = m.group(1)
    if totals := re.findall(r"^epoch\s+\d+/(\d+)", text, re.MULTILINE):
        info["total"] = totals[-1]
    elif (m := re.search(r"^# epochs\s*:\s*(\d+)", text, re.MULTILINE)) and m.group(1) != "0":
        info["total"] = m.group(1)                 # fichier d'historique (0 = sans limite)
    if m := re.search(r"\beta\s*:?\s*(\d[\d.eE+-]*)", text):
        info["eta"] = m.group(1)
    if m := re.search(r"^# date\s*:\s*(.+)$", text, re.MULTILINE):
        info["date"] = m.group(1).strip()
    if m := re.search(r"\bseed\s*:?\s*(\d+)", text):
        info["seed"] = m.group(1)
    return info


def parse_csv(lines: list[str]) -> pd.DataFrame:
    """CSV a partir de la ligne d'en-tete 'epoch,...' (ce qui precede est ignore)."""
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("epoch,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def load_metrics(text: str) -> pd.DataFrame:
    """Lit les metriques (sortie de ./mlp ou CSV) et verifie leur contenu."""
    lines = text.splitlines()
    if any(line.strip().startswith("epoch,") for line in lines):
        df = parse_csv(lines)
    else:
        df = parse_log(lines)
    if df.empty:
        raise ValueError("no epoch found (expected lines like 'epoch 01/70 - loss: 0.6882')")

    columns = [c for c in df.columns if c in available_columns()]
    if not columns:
        raise ValueError("no metric column (expected train_loss, val_loss, train_accuracy or val_accuracy)")
    for col in ["epoch", *columns]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"column {col} is not numeric")
    return df


def available_columns() -> set[str]:
    return {f"{split}_{metric}" for split in SPLITS for metric in METRICS}


def card(sub: SubFigure, width: float, height: float) -> None:
    """Fond arrondi derriere une zone de la figure (width, height : taille approx. en pouces).

    La carte est en retrait de quelques centiemes de pouce : ca laisse un espace entre
    deux cartes voisines et avec le bord de la figure.
    """
    sub.set_facecolor("none")
    radius, gap = 0.14, 0.06                    # rayon des coins et demi-espace, en pouces
    mx, my = gap / width, gap / height
    sub.add_artist(FancyBboxPatch(
        (mx, my), 1 - 2 * mx, 1 - 2 * my, transform=sub.transSubfigure, zorder=-10,
        boxstyle=f"round,pad=0,rounding_size={radius / width}", mutation_aspect=width / height,
        fc=theme["card"], ec=theme["border"], lw=1))


def style(ax: Axes, title: str) -> None:
    ax.set_facecolor("none")
    ax.set_title(title, loc="left", color=theme["text"], fontweight="bold", fontsize=12, pad=14)
    ax.set_xlabel("Epoch", color=theme["text2"], fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color=theme["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=theme["text2"], labelsize=9, length=0, pad=6)


def gradient_fill(ax: Axes, x: np.ndarray, y: np.ndarray, color: str, base: float) -> None:
    """Degrade de la couleur de la courbe vers la transparence, entre la courbe et base."""
    if len(x) < 2:
        return
    xlim, ylim = ax.get_xlim(), ax.get_ylim()   # imshow les modifie : on les remet apres
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = np.linspace(0.30, 0.0, 256)[:, None] ** 1.3
    top = max(float(np.nanmax(y)), base)
    im = ax.imshow(rgba, aspect="auto", origin="upper", zorder=1, interpolation="bilinear",
                   extent=(float(x[0]), float(x[-1]), base, top))
    clip = Polygon([(x[0], base), *zip(x, y), (x[-1], base)], closed=True,
                   transform=ax.transData, fc="none", ec="none")
    ax.add_patch(clip)
    im.set_clip_path(clip)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def draw(ax: Axes, df: pd.DataFrame, metric: str) -> None:
    """Trace une metrique pour chaque split present (entrainement, validation)."""
    marker = "o" if len(df) == 1 else None      # une seule epoch : un point, pas une ligne
    for split, label in SPLITS.items():
        col = f"{split}_{metric}"
        if col in df.columns:
            ax.plot(df["epoch"], df[col], color=theme[split], lw=2.2, marker=marker, label=label,
                    solid_capstyle="round", zorder=3)


def fills(ax: Axes, df: pd.DataFrame, metric: str) -> None:
    """Degrade sous une seule courbe (deux degrades superposes donnent une teinte boueuse) :
    la validation, la mesure qui compte, sinon l'entrainement. A appeler une fois les limites fixees."""
    for split in ("val", "train"):
        col = f"{split}_{metric}"
        if col in df.columns and df[col].notna().any():
            data = df[["epoch", col]].dropna()
            gradient_fill(ax, data["epoch"].to_numpy(float), data[col].to_numpy(float),
                          theme[split], ax.get_ylim()[0])
            return


def spread_labels(ax: Axes, ends: list[tuple[str, float, float]]) -> list[float]:
    """Hauteur de chaque etiquette : on n'ecarte que celles qui finissent presque au meme x,
    et chaque groupe reste centre sur ses points (dans les limites de l'axe)."""
    (x0, x1), (lo, hi) = ax.get_xlim(), ax.get_ylim()
    gap, near = (hi - lo) * 0.06, (x1 - x0) * 0.04     # ~ une ligne de texte ; ~ meme abscisse
    out = [y for _, _, y in ends]
    order = sorted(range(len(ends)), key=lambda i: ends[i][1])
    groups: list[list[int]] = []
    for i in order:
        if groups and ends[i][1] - ends[groups[-1][-1]][1] <= near:
            groups[-1].append(i)
        else:
            groups.append([i])
    for group in groups:
        group.sort(key=lambda i: ends[i][2])
        ys = [ends[i][2] for i in group]
        placed = [ys[0]]
        for y in ys[1:]:
            placed.append(max(y, placed[-1] + gap))
        shift = (sum(ys) - sum(placed)) / len(placed)  # recentre le groupe sur ses points
        shift = min(max(shift, lo - placed[0]), hi - placed[-1])
        for i, y in zip(group, placed):
            out[i] = y + shift
    return out


def place_end_labels(ax: Axes, ends: list[tuple[str, float, float]], metric: str,
                     pulse: float | None = None) -> None:
    """Point final et valeur de chaque courbe (couleur, x, y), ecartes s'ils se chevauchent.

    pulse (0 -> 1, animation) : le halo grandit en s'effacant, comme une onde.
    """
    if not ends:
        return
    fmt = (lambda v: f"{v:.1%}") if metric == "accuracy" else (lambda v: f"{v:.3f}")
    labelled, seen = [], set()                  # courbes confondues : une seule etiquette
    for e in ends:
        if (e[1], fmt(e[2])) not in seen:
            seen.add((e[1], fmt(e[2])))
            labelled.append(e)
    heights = dict(zip(map(id, labelled), spread_labels(ax, labelled)))
    for color, x, y in ends:
        if pulse is None:
            ax.plot(x, y, "o", ms=15, color=color, alpha=0.22, mew=0, zorder=4, clip_on=False)  # halo
        else:
            ax.plot(x, y, "o", ms=10 + 18 * pulse, color=color, alpha=0.45 * (1 - pulse) ** 1.5,
                    mew=0, zorder=4, clip_on=False)
        ax.plot(x, y, "o", ms=6.5, color=color, mec=theme["card"], mew=1.5, zorder=5, clip_on=False)
    for e in labelled:
        x, ty = e[1], heights[id(e)]
        ax.annotate(fmt(e[2]), (x, ty), xytext=(10, 0), textcoords="offset points", va="center",
                    color=theme["text"], fontsize=10, fontweight="bold", annotation_clip=False, zorder=6,
                    bbox={"boxstyle": "round,pad=0.25", "fc": theme["card"], "ec": "none", "alpha": 0.85})


def last_point(df: pd.DataFrame, col: str) -> tuple[float, float] | None:
    if col not in df.columns or not df[col].notna().any():
        return None
    last = df[df[col].notna()].iloc[-1]
    return float(last["epoch"]), float(last[col])


def end_labels(ax: Axes, df: pd.DataFrame, metric: str, pulse: float | None = None) -> None:
    """Valeur finale de chaque courbe (entrainement, validation), au bout de la ligne."""
    ends = [(theme[split], *pt) for split in SPLITS if (pt := last_point(df, f"{split}_{metric}"))]
    place_end_labels(ax, ends, metric, pulse)


def best_epoch(df: pd.DataFrame) -> tuple[str, pd.Series] | None:
    """Epoch au cout le plus bas : en validation si dispo, sinon en entrainement.

    Les valeurs sont arrondies a 4 decimales : en cas d'egalite on garde la derniere.
    """
    for split in ("val", "train"):
        col = f"{split}_loss"
        if col in df.columns and df[col].notna().any():
            return split, df.loc[df[col][::-1].idxmin()]
    return None


def mark_best(ax: Axes, df: pd.DataFrame, best: tuple[str, pd.Series] | None, label: bool) -> None:
    """Ligne pointillee a la meilleure epoch, et zone grisee apres si la validation stagne."""
    if not best or len(df) < 2:
        return
    split, row = best
    first, last, at = df["epoch"].iloc[0], df["epoch"].iloc[-1], row["epoch"]
    if last - at < (last - first) * 0.05:       # meilleure epoch tout au bout : rien a signaler
        return
    ax.axvspan(at, last, color=theme["shade"], zorder=0, lw=0)
    ax.axvline(at, color=theme["text2"], lw=1, ls=(0, (4, 3)), zorder=2)
    if label:
        ax.annotate(f"meilleure epoch ({at:.0f})\nla {SPLITS[split].lower()} ne progresse plus",
                    (at, 1), xycoords=("data", "axes fraction"), xytext=(8, -4),
                    textcoords="offset points", va="top", fontsize=9, color=theme["text2"])


def tile(sub: SubFigure, size: tuple[float, float], label: str, value: str, hint: str = "",
         accent: str | None = None) -> None:
    """Une tuile : petit titre, gros chiffre, precision en dessous."""
    card(sub, *size)
    x = 0.08
    if accent:                                  # pastille de la couleur de la courbe concernee
        sub.text(x, 0.78, "●", color=accent, fontsize=9, va="center", transform=sub.transSubfigure)
        x += 0.05
    sub.text(x, 0.78, label.upper(), color=theme["text2"], fontsize=8.5, fontweight="bold",
             va="center", transform=sub.transSubfigure)
    sub.text(0.08, 0.45, value, color=theme["text"], fontsize=24, fontweight="bold",
             va="center", transform=sub.transSubfigure)
    if hint:
        sub.text(0.08, 0.15, hint, color=theme["text2"], fontsize=9, va="center",
                 transform=sub.transSubfigure)


def tiles_content(df: pd.DataFrame, info: dict[str, str],
                  best: tuple[str, pd.Series] | None) -> list[tuple[str, str, str, str | None]]:
    """(titre, valeur, precision, couleur de pastille) pour chaque tuile."""
    last = df.iloc[-1]
    tiles: list[tuple[str, str, str, str | None]] = []
    if "network" in info:
        sizes = " · ".join(f"{info[k]} {name}" for k, name in (("x_train", "train"), ("x_valid", "valid"))
                           if k in info)
        tiles.append(("Réseau", info["network"], sizes, None))
    for split in ("val", "train"):              # la precision la plus parlante : la validation
        col = f"{split}_accuracy"
        if col in df.columns and pd.notna(last[col]):
            other = "train" if split == "val" else "val"
            hint = f"{SPLITS[other].lower()} {last[f'{other}_accuracy']:.1%}" \
                if f"{other}_accuracy" in df.columns else ""
            tiles.append((f"Précision {SPLITS[split].lower()}", f"{last[col]:.1%}", hint, theme[split]))
            break
    if best:
        split, row = best
        tiles.append((f"Meilleur coût {SPLITS[split].lower()}", f"{row[f'{split}_loss']:.4f}",
                      f"à l'epoch {row['epoch']:.0f}", theme[split]))
    epochs = f"{last['epoch']:.0f}"
    total = info.get("total")
    tiles.append(("Epochs", epochs, f"sur {total}" if total and total != epochs else "", None))
    return tiles


def metrics_in(df: pd.DataFrame) -> list[str]:
    return [m for m in METRICS if any(f"{s}_{m}" in df.columns for s in SPLITS)]


def new_figure() -> Figure:
    fig = plt.figure(figsize=FIG_SIZE, layout="constrained", facecolor=theme["bg"])
    fig.get_layout_engine().set(w_pad=0.18, h_pad=0.16, wspace=0.02, hspace=0.02)
    return fig


def make_figure(df: pd.DataFrame, info: dict[str, str] | None = None) -> Figure:
    fig = new_figure()
    render(fig, df, info or {})
    return fig


Limits = dict[str, tuple[tuple[float, float], tuple[float, float]]]   # metrique -> (xlim, ylim)


def render(fig: Figure, df: pd.DataFrame, info: dict[str, str], limits: Limits | None = None,
           pulse: float | None = None) -> None:
    """Efface la figure : titre, une rangee de chiffres cles, puis une carte par graphique.

    Pour l'animation : limits fige les axes (sinon ils sautent a chaque image),
    pulse (0 -> 1) fait battre le halo des points finaux."""
    fig.clear()
    fig.suptitle("Entraînement du perceptron multicouche", x=0.016, ha="left",
                 color=theme["text"], fontsize=17, fontweight="bold")
    width, height = FIG_SIZE
    top, bottom = fig.subfigures(2, 1, height_ratios=[TILES_RATIO, 4])
    top.set_facecolor("none")
    bottom.set_facecolor("none")
    row_h = height * 0.92                       # place restante sous le titre
    best = best_epoch(df)

    content = tiles_content(df, info, best)
    tile_size = (width / len(content), row_h * TILES_RATIO / (TILES_RATIO + 4))
    for sub, (label, value, hint, accent) in zip(np.atleast_1d(top.subfigures(1, len(content))), content):
        tile(sub, tile_size, label, value, hint, accent)

    metrics = metrics_in(df)
    chart_size = (width / len(metrics), row_h * 4 / (TILES_RATIO + 4))
    titles = {"loss": "Coût moyen (entropie croisée)", "accuracy": "Précision"}
    for i, (sub, metric) in enumerate(zip(np.atleast_1d(bottom.subfigures(1, len(metrics))), metrics)):
        card(sub, *chart_size)
        ax = sub.subplots()
        draw(ax, df, metric)
        style(ax, titles[metric])
        if limits:
            ax.set_xlim(limits[metric][0])
        elif len(df) == 1:                      # une seule epoch : sinon l'axe affiche 0.945, 0.960...
            at = df["epoch"].iloc[0]
            ax.set_xlim(at - 1, at + 1)
            ax.set_xticks([at])
        if metric == "loss":
            ax.set_ylim(bottom=0)
        else:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.set_ylim(top=1.0)
        if limits:
            ax.set_ylim(limits[metric][1])
        mark_best(ax, df, best, label=(i == 0))
        fills(ax, df, metric)
        end_labels(ax, df, metric, pulse)
        handles, labels = ax.get_legend_handles_labels()
        if i == len(metrics) - 1 and len(handles) > 1:   # une seule legende, en haut a droite
            ax.legend(handles, labels, loc="lower right", bbox_to_anchor=(1, 1.01), ncols=2,
                      frameon=False, labelcolor=theme["text2"], fontsize=9, handlelength=1.4)


Run = tuple[str, pd.DataFrame, dict[str, str]]   # (nom affiche, metriques, contexte)


def run_label(path: str, info: dict[str, str]) -> str:
    """Nom court d'un run : sa date (mois-jour heure), sinon le nom du fichier."""
    return info["date"][5:16] if "date" in info else shorten(Path(path).stem, 13)


def shorten(text: str, size: int) -> str:
    """Coupe un texte trop long pour sa colonne."""
    return text if len(text) <= size else text[:size - 1].rstrip(" ·") + "…"


def hidden_layers(info: dict[str, str]) -> tuple[str, str]:
    """(nombre de couches cachees, neurones de chacune), lus dans "30 → 24 → 24 → 2"."""
    if "network" not in info:
        return "—", "—"
    hidden = [n.strip() for n in info["network"].split("→")][1:-1]
    return str(len(hidden)), " · ".join(hidden) or "—"


def primary(df: pd.DataFrame, metric: str) -> str | None:
    """Colonne qui represente le run : la validation si elle existe, sinon l'entrainement."""
    for split in ("val", "train"):
        col = f"{split}_{metric}"
        if col in df.columns and df[col].notna().any():
            return col
    return None


class Switch:
    """Interrupteur dessine dans une carte : il affiche ou masque les courbes d'un run."""

    WIDTH, HEIGHT = 0.32, 0.17                  # en pouces

    def __init__(self, sub: SubFigure, size: tuple[float, float], x: float, y: float, color: str,
                 name: plt.Text, reach: float) -> None:
        self.x, self.y, self.color, self.name = x, y, color, name
        self.w, self.h = self.WIDTH / size[0], self.HEIGHT / size[1]
        self.reach = reach                      # demi-hauteur de la zone cliquable
        self.track = FancyBboxPatch(
            (x, y - self.h / 2), self.w, self.h, transform=sub.transSubfigure, lw=1,
            boxstyle=f"round,pad=0,rounding_size={self.w * self.HEIGHT / self.WIDTH / 2}",
            mutation_aspect=size[0] / size[1])
        sub.add_artist(self.track)
        self.knob = plt.Line2D([x], [y], marker="o", ms=8, mec="none", transform=sub.transSubfigure, zorder=5)
        sub.add_artist(self.knob)
        self.set(True)

    def set(self, on: bool) -> None:
        self.track.set(fc=self.color if on else theme["border"], ec=self.color)
        self.knob.set_xdata([self.x + self.w * (0.73 if on else 0.27)])
        self.knob.set_markerfacecolor("#ffffff" if on else theme["text2"])
        self.name.set_color(theme["text"] if on else theme["text2"])

    def hit(self, x: float, y: float) -> bool:
        """Clic sur l'interrupteur ou sur le nom du run."""
        return self.x - 0.01 <= x <= 0.135 and abs(y - self.y) <= self.reach


def render_table(sub: SubFigure, size: tuple[float, float], runs: list[Run],
                 interactive: bool = False) -> list[Switch]:
    """Carte recapitulative : une ligne par run, le meilleur est marque.

    En mode interactif, la pastille de couleur devient un interrupteur ; ils sont renvoyes.
    """
    switches = []
    card(sub, *size)
    cols = [(0.035, "RUN"), (0.145, "COUCHES CACHÉES"), (0.255, "NEURONES PAR COUCHE"), (0.43, "ETA"),
            (0.485, "SEED"), (0.575, "EPOCHS"), (0.645, "MEILLEUR COÛT"), (0.755, "À L'EPOCH"),
            (0.83, "PRÉCISION FINALE"), (0.94, "")]
    scores = []
    for _, df, _ in runs:
        loss = primary(df, "loss")
        scores.append(float(df[loss].min()) if loss else float("inf"))
    winner = int(np.argmin(scores)) if np.isfinite(min(scores)) else -1

    rows = len(runs) + 1
    top, bottom = 0.84, 0.12
    step = (top - bottom) / max(rows - 1, 1)
    for x, name in cols:
        sub.text(x, top, name, color=theme["text2"], fontsize=8, fontweight="bold", va="center",
                 transform=sub.transSubfigure)
    for i, ((label, df, info), color) in enumerate(zip(runs, run_colors)):
        y = top - step * (i + 1)
        loss, acc = primary(df, "loss"), primary(df, "accuracy")
        best = df.loc[df[loss][::-1].idxmin()] if loss else None
        split = "" if loss is None or loss.startswith("val") else " (train)"
        n_layers, neurons = hidden_layers(info)
        cells = [
            n_layers,
            shorten(neurons, 32),
            info.get("eta", "—"),
            info.get("seed", "—"),
            f"{df['epoch'].iloc[-1]:.0f}",
            f"{best[loss]:.4f}{split}" if best is not None else "—",
            f"{best['epoch']:.0f}" if best is not None else "—",
            f"{df[acc].dropna().iloc[-1]:.1%}" if acc else "—",
        ]
        name = sub.text(0.064 if interactive else 0.055, y, label, color=theme["text"], fontsize=10,
                        fontweight="bold", va="center", transform=sub.transSubfigure)
        if interactive:
            switches.append(Switch(sub, size, 0.035, y, color, name, reach=step / 2))
        else:
            sub.text(0.035, y, "●", color=color, fontsize=11, va="center", transform=sub.transSubfigure)
        for (x, _), cell in zip(cols[1:], cells):
            sub.text(x, y, cell, color=theme["text"], fontsize=10, va="center", transform=sub.transSubfigure)
        if i == winner and len(runs) > 1:
            sub.text(0.94, y, "★ meilleur", color=theme["text"], fontsize=9, fontweight="bold",
                     va="center", transform=sub.transSubfigure)
    return switches


def render_compare(fig: Figure, runs: list[Run], interactive: bool = False) -> None:
    """Plusieurs runs sur les memes graphiques : trait plein = validation, pointilles = entrainement.

    En mode interactif (fenetre), un clic sur l'interrupteur d'un run masque ou reaffiche ses courbes.
    """
    fig.clear()
    fig.suptitle(f"Comparaison de {len(runs)} entraînements", x=0.016, ha="left",
                 color=theme["text"], fontsize=17, fontweight="bold")
    width, height = fig.get_size_inches()
    table_ratio = 0.55 + 0.22 * len(runs)
    top, bottom = fig.subfigures(2, 1, height_ratios=[table_ratio, 4])
    top.set_facecolor("none")
    bottom.set_facecolor("none")
    row_h = height * 0.92
    switches = render_table(top, (width, row_h * table_ratio / (table_ratio + 4)), runs, interactive)

    metrics = [m for m in METRICS if any(primary(df, m) for _, df, _ in runs)]
    chart_size = (width / len(metrics), row_h * 4 / (table_ratio + 4))
    axes = []
    for sub, metric in zip(np.atleast_1d(bottom.subfigures(1, len(metrics))), metrics):
        card(sub, *chart_size)
        axes.append((sub.subplots(), metric))
    visible = [True] * len(runs)

    def draw_charts() -> None:
        for ax, metric in axes:
            draw_compare(ax, runs, metric, visible, key=ax is axes[-1][0])

    draw_charts()
    if not interactive:
        return

    def on_click(event) -> None:
        toolbar = fig.canvas.toolbar
        if event.button != 1 or (toolbar is not None and toolbar.mode):     # zoom ou deplacement en cours
            return
        x, y = top.transSubfigure.inverted().transform((event.x, event.y))
        for i, switch in enumerate(switches):
            if switch.hit(x, y):
                visible[i] = not visible[i]
                switch.set(visible[i])
                draw_charts()
                fig.canvas.draw_idle()
                return

    fig.canvas.mpl_connect("button_press_event", on_click)


def draw_compare(ax: Axes, runs: list[Run], metric: str, visible: list[bool], key: bool) -> None:
    """Courbes des runs visibles ; les axes s'ajustent a ce qui est affiche."""
    ax.clear()
    ends = []
    for (_, df, _), color, shown in zip(runs, run_colors, visible):
        main_col = primary(df, metric)
        if main_col is None or not shown:
            continue
        train_col = f"train_{metric}"
        if main_col != train_col and train_col in df.columns:
            ax.plot(df["epoch"], df[train_col], color=color, lw=1.3, ls=(0, (3, 2)), alpha=0.65, zorder=2)
        ax.plot(df["epoch"], df[main_col], color=color, lw=2.2, solid_capstyle="round", zorder=3)
        if pt := last_point(df, main_col):
            ends.append((color, *pt))
    style(ax, {"loss": "Coût moyen (entropie croisée)", "accuracy": "Précision"}[metric])
    if metric == "loss":
        ax.set_ylim(bottom=0)
    else:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_ylim(top=1.0)
    if ends:
        place_end_labels(ax, ends, metric)
    if key:                                     # cle des styles de trait, en haut a droite
        lines = [plt.Line2D([], [], color=theme["text2"], lw=2.2, label="validation"),
                 plt.Line2D([], [], color=theme["text2"], lw=1.3, ls=(0, (3, 2)), label="entraînement")]
        ax.legend(handles=lines, loc="lower right", bbox_to_anchor=(1, 1.01), ncols=2, frameon=False,
                  labelcolor=theme["text2"], fontsize=9, handlelength=2.2)


def load_runs(paths: list[str]) -> list[Run]:
    runs = []
    for path in paths:
        text = read_text(path)
        try:
            df = load_metrics(text)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
        info = parse_info(text)
        runs.append((run_label(path, info), df, info))
    return runs


def live(refresh: float) -> None:
    """Lit l'entree standard ligne par ligne et redessine la figure au fil des epochs."""
    lines: list[str] = []
    done = threading.Event()

    def reader() -> None:                       # thread a part : readline bloque, la fenetre non
        for line in sys.stdin:
            lines.append(line)
        done.set()

    threading.Thread(target=reader, daemon=True).start()
    fig = new_figure()
    drawn = 0
    while plt.fignum_exists(fig.number):        # s'arrete si on ferme la fenetre
        if len(lines) != drawn:
            drawn = len(lines)
            try:
                text = "".join(lines[:drawn])
                render(fig, load_metrics(text), parse_info(text))
            except ValueError:                  # pas encore d'en-tete ou d'epoch
                pass
        if done.is_set() and drawn == len(lines):
            break
        plt.pause(refresh)
    if plt.fignum_exists(fig.number):
        load_metrics("".join(lines))            # rien de tracable : leve l'erreur explicite
        plt.show()                              # entrainement fini : la fenetre reste ouverte


def final_limits(df: pd.DataFrame) -> Limits:
    """Limites des axes pour tout l'entrainement : l'animation les garde du debut a la fin."""
    first, last = float(df["epoch"].iloc[0]), float(df["epoch"].iloc[-1])
    xlim = (first - 1, last + 1) if first == last else (first, last)
    limits: Limits = {}
    for metric in metrics_in(df):
        cols = [f"{s}_{metric}" for s in SPLITS if f"{s}_{metric}" in df.columns]
        lo, hi = float(np.nanmin(df[cols].to_numpy())), float(np.nanmax(df[cols].to_numpy()))
        margin = (hi - lo) * 0.05 or 0.05
        if metric == "loss":
            limits[metric] = (xlim, (0.0, hi + margin))
        else:
            limits[metric] = (xlim, (max(0.0, lo - margin), 1.0))
    return limits


def animate(df: pd.DataFrame, info: dict[str, str], duration: float, fps: int,
            save: Path | None) -> None:
    """Rejoue l'entrainement : les courbes se dessinent epoch apres epoch, puis la fin reste affichee."""
    n = len(df)
    steps = np.unique(np.linspace(1, n, max(2, int(duration * fps))).round().astype(int))
    frames = [*steps, *[n] * int(fps * 1.5)]   # derniere image tenue 1,5 s
    limits = final_limits(df)
    fig = new_figure()

    def update(i: int) -> list:
        pulse = (i % fps) / fps                 # une onde par seconde autour des points finaux
        render(fig, df.iloc[:frames[i]], info, limits, pulse)
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, repeat=False, blit=False)
    if save is None:
        plt.show()                              # le rendu prend ~0,15 s : plus lent qu'un fichier exporte
        return
    writer = PillowWriter(fps=fps) if save.suffix.lower() == ".gif" else FFMpegWriter(fps=fps, bitrate=4000)
    total = len(frames)

    def progress(i: int, _n: int) -> None:
        print(f"\rrendering frame {i + 1}/{total}", end="", file=sys.stderr, flush=True)

    anim.save(save, writer=writer, dpi=80, savefig_kwargs={"facecolor": fig.get_facecolor()},
              progress_callback=progress)
    print(f"\nsaved to {save}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace les courbes d'apprentissage.")
    parser.add_argument("metrics", nargs="*", default=[str(ROOT / "output/metrics.csv")],
                        help="fichier(s) de metriques, ou '-' pour l'entree standard ; "
                             f"plusieurs fichiers (jusqu'a {MAX_RUNS}) : comparaison des runs")
    parser.add_argument("--save", type=Path, help="enregistre l'image au lieu d'ouvrir une fenetre")
    parser.add_argument("--live", action="store_true",
                        help="redessine a chaque nouvelle epoch (avec '-' uniquement)")
    parser.add_argument("--refresh", type=float, default=0.2,
                        help="intervalle de rafraichissement en mode live, en secondes")
    parser.add_argument("--theme", choices=THEMES, default="dark", help="theme de la figure")
    parser.add_argument("--animate", action="store_true",
                        help="rejoue l'entrainement en animation ; avec --save, exporte en .gif ou .mp4")
    parser.add_argument("--duration", type=float, default=6.0, help="duree de l'animation, en secondes")
    parser.add_argument("--fps", type=int, default=24, help="images par seconde de l'animation")
    args = parser.parse_args()
    theme.update(THEMES[args.theme])
    run_colors[:] = RUN_COLORS[args.theme]
    compare = len(args.metrics) > 1
    if compare and (args.live or args.animate or "-" in args.metrics):
        parser.error("comparing several files can't be used with --live, --animate or '-'")
    if len(args.metrics) > MAX_RUNS:
        parser.error(f"at most {MAX_RUNS} files can be compared")
    source = args.metrics[0]
    if args.live and (source != "-" or args.save):
        parser.error("--live needs '-' (stdin) and can't be used with --save")
    if args.live and args.animate:
        parser.error("--live and --animate can't be used together")
    if args.duration <= 0 or args.fps <= 0:
        parser.error("--duration and --fps must be positive")
    if args.animate and args.save and args.save.suffix.lower() not in (".gif", ".mp4"):
        parser.error("--animate --save needs a .gif or .mp4 file")
    try:
        if args.live:
            live(args.refresh)
            return
        if compare:
            runs = load_runs(args.metrics)
            height = FIG_SIZE[1] + 0.3 * max(0, len(runs) - 3)
            fig = plt.figure(figsize=(FIG_SIZE[0], height), layout="constrained", facecolor=theme["bg"])
            fig.get_layout_engine().set(w_pad=0.18, h_pad=0.16, wspace=0.02, hspace=0.02)
            render_compare(fig, runs, interactive=args.save is None)
            if args.save:
                fig.savefig(args.save, dpi=150, facecolor=fig.get_facecolor())
                print(f"saved to {args.save}")
            else:
                plt.show()
            return
        text = read_text(source)
        if args.animate:
            animate(load_metrics(text), parse_info(text), args.duration, args.fps, args.save)
            return
        fig = make_figure(load_metrics(text), parse_info(text))
        if args.save:
            fig.savefig(args.save, dpi=150, facecolor=fig.get_facecolor())
            print(f"saved to {args.save}")
        else:
            plt.show()
    except FileNotFoundError as e:
        print(f"error: file not found: {e.filename}", file=sys.stderr)
        sys.exit(1)
    except (OSError, ValueError) as e:          # inclut les CSV vides ou illisibles
        print(f"error: {' '.join(args.metrics)}: {e}" if not compare else f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
