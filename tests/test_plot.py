"""Exploration des courbes (scripts/plot.py) : zoom a la molette et lecture des valeurs, souris simulee."""
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseEvent

import plot


@pytest.fixture
def frame() -> pd.DataFrame:
    """La validation remonte apres l'epoch 60 : surapprentissage."""
    n = range(1, 101)
    return pd.DataFrame({
        "epoch": n,
        "train_loss": [1 / e for e in n], "val_loss": [0.2 + abs(e - 60) / 1000 for e in n],
        "train_accuracy": [0.5 + e / 250 for e in n], "val_accuracy": [0.5 + e / 300 for e in n]})


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def mouse(fig, name, ax, epoch, y, **kwargs):
    x, y = ax.transData.transform((epoch, y))
    fig.canvas.callbacks.process(name, MouseEvent(name, fig.canvas, x, y, **kwargs))


def views(fig):
    return [(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes]


def test_scroll_zooms_on_cursor_and_double_click_resets(frame):
    fig = plot.make_figure(frame)
    explorer = plot.Explorer(fig)
    fig.canvas.draw()
    full = views(fig)
    loss, acc = fig.axes
    for _ in range(8):
        mouse(fig, "scroll_event", loss, 60, 0.2, step=1)
    (x0, x1), (y0, y1) = views(fig)[0]
    assert x0 < 60 < x1 and x1 - x0 < 25
    assert y0 < 1 / x1 < 0.2 < y1 < 0.25                    # echelle ajustee aux deux courbes visibles
    assert acc.get_xlim() == (x0, x1)                       # memes epochs sur les deux graphiques
    assert not any(m.get_visible() for m in loss.lines if hasattr(m, "anchor"))     # epoch 100 hors champ
    mouse(fig, "button_press_event", loss, 60, 0.2, button=1, dblclick=True)
    assert views(fig) == full
    assert all(m.get_visible() for m in loss.lines)


def test_zooming_out_stops_at_the_full_view(frame):
    fig = plot.make_figure(frame)
    explorer = plot.Explorer(fig)
    fig.canvas.draw()
    full = views(fig)
    for step in (3, 2, -1, -5, -5):
        mouse(fig, "scroll_event", fig.axes[1], 30, 0.6, step=step)
    assert views(fig) == full


def drag(fig, ax, dx, dy):
    """Clic au centre du graphique, deplacement de (dx, dy) en parts de sa taille, puis relache."""
    x, y = ax.transAxes.transform((0.5, 0.5))
    to = (x + dx * ax.bbox.width, y + dy * ax.bbox.height)
    for name, at in (("button_press_event", (x, y)), ("motion_notify_event", to), ("button_release_event", to)):
        fig.canvas.callbacks.process(name, MouseEvent(name, fig.canvas, *at, button=1))


def test_drag_moves_the_zoomed_view(frame):
    fig = plot.make_figure(frame)
    explorer = plot.Explorer(fig)
    fig.canvas.draw()
    full = views(fig)
    loss, acc = fig.axes
    drag(fig, loss, 0.3, 0.3)
    assert views(fig) == full                               # vue entiere : rien a deplacer
    mouse(fig, "scroll_event", loss, 50, 0.2, step=5)
    fig.canvas.draw()
    (x0, x1), (y0, y1) = views(fig)[0]
    drag(fig, loss, -0.25, 0)                               # vers la gauche : epochs suivantes
    assert loss.get_xlim() == pytest.approx((x0 + (x1 - x0) / 4, x1 + (x1 - x0) / 4), abs=0.1)   # au pixel pres
    assert loss.get_ylim() == pytest.approx((y0, y1))
    assert acc.get_xlim() == loss.get_xlim()
    drag(fig, loss, -50, -50)                               # bloque au bord de la vue entiere
    assert loss.get_xlim()[1] == pytest.approx(full[0][0][1])
    assert loss.get_ylim()[1] == pytest.approx(full[0][1][1])
    here = views(fig)
    mouse(fig, "motion_notify_event", loss, 90, 0.3)        # bouton relache : plus de deplacement
    assert views(fig) == here


def test_zoom_survives_a_redraw(frame):
    fig = plot.new_figure()
    explorer = plot.Explorer(fig)                           # comme en live : figure encore vide
    plot.render(fig, frame[:80], {})
    explorer.refresh()
    fig.canvas.draw()
    mouse(fig, "scroll_event", fig.axes[0], 60, 0.2, step=4)
    zoomed = views(fig)
    explorer.remember()
    plot.render(fig, frame, {})
    explorer.refresh()
    assert views(fig)[0] == zoomed[0]
    mouse(fig, "button_press_event", fig.axes[0], 60, 0.2, button=1, dblclick=True)
    assert fig.axes[0].get_xlim()[1] > 100                  # la vue entiere suit les nouvelles epochs


def test_values_at_epoch(frame):
    fig = plt.figure()
    plot.render_compare(fig, [("a", frame, {}), ("a", frame[:50], {})])
    curves = [line for line in fig.axes[0].lines if hasattr(line, "curve")]
    at_50, at_60 = (plot.Explorer.values_at(curves, e) for e in (50.0, 60.0))
    assert len(at_50) == 2                                  # meme nom (meme minute) : pas confondus
    assert len(at_60) == 1                                  # le second run s'arrete a 50
    assert at_60[0][2] == pytest.approx({"val": 0.2, "train": 1 / 60})


def test_hover_draws_nothing_permanent(frame):
    fig = plot.make_figure(frame)
    explorer = plot.Explorer(fig)
    fig.canvas.draw()
    before = bytes(fig.canvas.buffer_rgba())
    count = len(fig.axes[0].get_children())
    mouse(fig, "motion_notify_event", fig.axes[0], 60, 0.2)
    assert bytes(fig.canvas.buffer_rgba()) != before
    assert len(fig.axes[0].get_children()) == count
    explorer.on_leave(None)
    assert bytes(fig.canvas.buffer_rgba()) == before


@pytest.mark.parametrize("hidden", [[], [24, 24], [24] * 3, [24] * 5, [128] * 8, [24] * 12])
def test_network_fits_in_its_tile(frame, hidden):
    network = " → ".join(map(str, [30, *hidden, 2]))
    fig = plot.make_figure(frame, {"network": network, "x_train": "455"})
    fig.canvas.draw()
    tile = fig.subfigs[0].subfigs[0]
    title, value, hint = tile.texts
    assert value.get_text().replace("\n", " ") == network    # rien n'est coupe
    box = value.get_window_extent()
    assert box.x1 < tile.bbox.x1 - 5
    assert hint.get_window_extent().y1 < box.y0 and box.y1 < title.get_window_extent().y0
