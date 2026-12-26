"""Historique des entrainements : un tableau des runs enregistres par ./mlp dans output/history/.

    python scripts/history.py                 # du plus ancien au plus recent
    python scripts/history.py --sort loss     # du meilleur au moins bon (cout de validation)
    python scripts/history.py --last 5

Pour comparer des runs sur un graphique :
    python scripts/plot.py output/history/<run1>.csv output/history/<run2>.csv
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from plot import ROOT, hidden_layers, load_metrics, parse_info, primary

HISTORY = ROOT / "output/history"


def summarize(path: Path) -> dict | None:
    """Une ligne du tableau ; None si le fichier ne contient pas encore d'epoch."""
    text = path.read_text()
    try:
        df = load_metrics(text)
    except ValueError:
        return None
    info = parse_info(text)
    n_layers, neurons = hidden_layers(info)
    loss, acc = primary(df, "loss"), primary(df, "accuracy")
    best = df.loc[df[loss][::-1].idxmin()] if loss else None
    return {
        "file": path,
        "date": info.get("date", path.stem[:15]),
        "layers": n_layers,
        "neurons": neurons,
        "eta": info.get("eta", "—"),
        "seed": info.get("seed", "—"),
        "epochs": f"{df['epoch'].iloc[-1]:.0f}" + (f"/{info['total']}" if info.get("total", "") not in ("",
                                                   f"{df['epoch'].iloc[-1]:.0f}") else ""),
        "best": float(best[loss]) if best is not None else float("inf"),
        "best_epoch": f"{best['epoch']:.0f}" if best is not None else "—",
        "split": "val" if loss and loss.startswith("val") else "train",
        "acc": float(df[acc].dropna().iloc[-1]) if acc else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tableau des entrainements enregistres.")
    parser.add_argument("dir", nargs="?", type=Path, default=HISTORY, help="dossier d'historique")
    parser.add_argument("--sort", choices=["date", "loss"], default="date",
                        help="ordre : chronologique, ou par meilleur cout")
    parser.add_argument("--last", type=int, help="seulement les N runs les plus recents")
    args = parser.parse_args()

    files = sorted(args.dir.glob("*.csv"))
    if not files:
        print(f"no run in {args.dir}, train a model first (make train)", file=sys.stderr)
        sys.exit(1)
    if args.last:
        files = files[-args.last:]
    rows = [r for r in map(summarize, files) if r]
    if args.sort == "loss":
        rows.sort(key=lambda r: r["best"])
    winner = min(rows, key=lambda r: r["best"]) if rows else None

    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    def paint(code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if color else s

    header = ["date", "couches cachées", "neurones", "eta", "seed", "epochs", "meilleur coût", "epoch", "précision", "fichier"]
    table = [[r["date"], r["layers"], r["neurons"], r["eta"], r["seed"], r["epochs"],
              f"{r['best']:.4f}" + ("" if r["split"] == "val" else " (train)"),
              r["best_epoch"], f"{r['acc']:.1%}" if r["acc"] is not None else "—",
              os.path.relpath(r["file"])] for r in rows]
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(header)]
    def fmt(cells: list[str]) -> str:              # colonnes alignees, sans espaces en fin de ligne
        return "   ".join(c.ljust(w) for c, w in zip(cells[:-1], widths)) + "   " + cells[-1]

    print(paint("2", fmt(header)))
    for r, row in zip(rows, table):
        line = fmt(row)
        print(paint("1;32", line + "  ★") if r is winner and len(rows) > 1 else line)
    print(paint("2", f"\n{len(rows)} run(s) — comparer : python scripts/plot.py <fichier> <fichier> ..."))


if __name__ == "__main__":
    main()
