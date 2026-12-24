"""Rebuild article figures from per-request observations and validate the published summary."""
import gzip
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from half_card_summary import summarize

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"mig": "Dynamic MIG", "mps": "MPS", "kai": "KAI + MPS",
          "hami-default": "HAMi default", "hami-force": "HAMi force"}
IDLE, BUSY, INK = "#9dcbd1", "#12616d", "#182d35"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#c2ccd0",
                     "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True})


def number(value):
    return f"{value:.1f}".replace(".", ",")


def read_data():
    rows, blocks = {}, {}
    published = {(r["mode"], r["phase"], r["workers"]): r
                 for r in json.loads((ROOT / "data/results.json").read_text())}
    for mode in LABELS:
        with gzip.open(ROOT / f"data/requests/{mode}.jsonl.gz", "rt") as source:
            blocks[mode] = [json.loads(line) for line in source]
        for row in summarize(blocks[mode]):
            key = mode, row["phase"], row["workers"]
            if any(value != published[key][field] for field, value in row.items()):
                raise ValueError(f"Summary does not match request records: {key}")
            rows[key] = row
    if set(rows) != set(published):
        raise ValueError("Unexpected summary rows")
    return rows, blocks


def save(fig, name):
    fig.savefig(ROOT / f"figures/{name}.png", dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def throughput(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.65))
    fig.subplots_adjust(left=.15, right=.97, top=.75, bottom=.15, wspace=.34)
    fig.text(.017, .975, "Сколько токенов выдаёт целевая модель", size=18, weight="bold", va="top")
    fig.legend(handles=[Patch(color=IDLE, label="Сосед простаивает"),
                        Patch(color=BUSY, label="У соседа 4 запроса")],
               loc="upper left", bbox_to_anchor=(.008, .907), ncol=2, frameon=False)
    for ax, workers, limit in zip(axes, (1, 4), (42, 155)):
        for y, mode in enumerate(LABELS):
            for phase, offset, color in (("idle", -.18, IDLE), ("busy", .18, BUSY)):
                row = rows[mode, phase, workers]
                rate = row["output_tps"]
                ax.barh(y+offset, rate, height=.28, color=color)
                low, high = sorted(row["block_tps"])
                ax.plot([low, high], [y+offset, y+offset], "|-", lw=1.2, ms=5, color=INK)
                ax.text(high+limit*.016, y+offset, number(rate), va="center", size=9)
        ax.set_yticks(range(5), list(LABELS.values()) if workers == 1 else [])
        ax.set_ylim(4.6, -.65)
        ax.set_xlim(0, limit)
        ax.set_xlabel("Выходные токены/с")
        ax.set_title("1 запрос к цели" if workers == 1 else "4 запроса к цели", weight="bold", size=12)
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#e2e8e9")
    save(fig, "throughput")


def latency(rows):
    matrix = [[rows[mode, phase, workers]["p95_ttft_ms"]
               for phase, workers in (("idle", 1), ("busy", 1), ("idle", 4), ("busy", 4))] for mode in LABELS]
    colors = ListedColormap(["#e6f2f1", "#afdad8", "#fedabd", "#9d3e2e"])
    norm = BoundaryNorm([0, 100, 200, 500, 2000], colors.N)
    fig, ax = plt.subplots(figsize=(9.1, 4.3))
    fig.subplots_adjust(left=.20, right=.98, bottom=.09, top=.72)
    fig.text(.02, .98, "Сколько миллисекунд проходит до первого токена", size=17, weight="bold", va="top")
    fig.text(.02, .88, "p95 по 64 запросам в каждой ячейке. Меньшее значение лучше.", size=11)
    ax.imshow(matrix, cmap=colors, norm=norm, aspect="auto")
    ax.set_xticks(range(4), ["1 · простой", "1 · сосед активен", "4 · простой", "4 · сосед активен"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(5), LABELS.values())
    ax.tick_params(length=0, pad=6)
    for y, values in enumerate(matrix):
        for x, value in enumerate(values):
            ax.text(x, y, number(value), ha="center", va="center", weight="bold",
                    color="white" if value >= 500 else INK)
    for x in (.5, 1.5, 2.5):
        ax.axvline(x, color="white", lw=4 if x == 1.5 else 1.5)
    for y in (.5, 1.5, 2.5, 3.5):
        ax.axhline(y, color="white", lw=1.5)
    ax.spines["bottom"].set_visible(False)
    save(fig, "ttft-p95")


def tail(blocks):
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    fig.subplots_adjust(left=.10, right=.97, bottom=.14, top=.72)
    fig.text(.015, .98, "Четверть запросов HAMi попала в длинный хвост", size=17, weight="bold", va="top")
    fig.text(.015, .895, "По 4 одновременных запроса к цели и к соседу. Каждая точка — один ответ.",
             size=11)
    series = [("kai", "#17636c", "o"), ("hami-default", "#ac5528", "s"), ("hami-force", "#7352a3", "^")]
    for mode, color, marker in series:
        values = sorted(r["ttft_ms"] for b in blocks[mode] if b["phase"] == "busy" and b["workers"] == 4
                        for r in b["requests"])
        ax.plot(range(1, len(values)+1), values, color=color, marker=marker, ms=3, lw=1.25, label=LABELS[mode])
    ax.axhline(500, color="#687880", ls="--", lw=1)
    ax.text(2, 530, "500 мс", color="#53676d", size=10)
    ax.set(xlim=(0, 65), ylim=(0, 1310), xlabel="Номер запроса после сортировки по TTFT", ylabel="TTFT, мс")
    ax.grid(axis="y", color="#e1e7e9")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.005,.845),
               ncol=3, frameon=False)
    save(fig, "latency-tail")


if __name__ == "__main__":
    summary, raw = read_data()
    throughput(summary)
    latency(summary)
    tail(raw)
