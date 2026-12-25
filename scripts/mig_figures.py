"""Generate the Russian Dynamic MIG placement figures from the published observations."""
from collections import defaultdict
import json
from pathlib import Path
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mig-scheduling"
INK, MUTED = "#182d35", "#4d6069"
QWEN, ANCHOR, PROBE, FREE = "#34506c", "#745faf", "#12768a", "#e7edf0"
SCHEDULERS = {"default-scheduler": "default-scheduler", "kai-scheduler": "KAI"}
SCENARIOS = {
    "three-small": "Три 1g.10gb\nB свободна",
    "mixed": "1g.10gb → 2g.20gb → 1g.20gb\nB свободна",
    "two-small-seeded": "Два 1g.10gb\nB частично занята",
}
LARGE = ("full", "4g.40gb", "3g.40gb")
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def read_data():
    cases = defaultdict(list)
    baseline = {}
    for path in sorted(DATA.glob("*.jsonl")):
        with path.open() as stream:
            header = json.loads(next(stream))
            for line in stream:
                row = json.loads(line)
                key = row["scenario"], row["scheduler"]
                cases[key].append(row)
                baseline[row["scenario"]] = header["baseline"]
    expected = {(scenario, scheduler) for scenario in SCENARIOS for scheduler in SCHEDULERS}
    if set(cases) != expected or any(len(rows) != 6 for rows in cases.values()):
        raise ValueError("Expected six repetitions per scenario and scheduler")
    return cases, baseline


def save(fig, name):
    fig.savefig(ROOT / f"figures/{name}.png", dpi=155, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def success(cases):
    counts, display = [], []
    labels = []
    for scenario, title in SCENARIOS.items():
        for scheduler, label in SCHEDULERS.items():
            runs = cases[scenario, scheduler]
            row, annotations = [], []
            for profile in LARGE:
                outcomes = [r["large"][profile] for r in runs if profile in r["large"]]
                if outcomes:
                    successes = sum("sm" in outcome for outcome in outcomes)
                    row.append(successes)
                    annotations.append(f"{successes}/{len(outcomes)}")
                else:
                    row.append(-1)
                    annotations.append("—")
            counts.append(row)
            display.append(annotations)
            labels.append(f"{title} · {label}".replace("\n", " · "))
    fig, axis = plt.subplots(figsize=(11.2, 5.2))
    fig.subplots_adjust(left=.53, right=.985, bottom=.08, top=.73)
    fig.text(.017, .975, "Какие крупные профили остались доступны", size=19, weight="bold", va="top")
    fig.text(.017, .875, "Успешные CUDA-запуски из шести. Крупные профили проверялись отдельно.", size=11)
    colors = ListedColormap(["#e9edf0", "#f7e4dc", "#e4ece8", "#12616d"])
    axis.imshow(counts, cmap=colors, norm=BoundaryNorm([-1.5, -.5, .5, 5.5, 6.5], colors.N), aspect="auto")
    axis.set_xticks(range(len(LARGE)), ["Целая GPU", "4g.40gb", "3g.40gb"])
    axis.xaxis.tick_top()
    axis.set_yticks(range(len(labels)), labels)
    axis.tick_params(length=0, pad=8)
    for y, row in enumerate(display):
        for x, label in enumerate(row):
            axis.text(x, y, label, ha="center", va="center", size=13, weight="bold",
                      color="white" if counts[y][x] == 6 else INK)
    for y in range(len(labels) - 1):
        axis.axhline(y + .5, color="white", lw=3 if y % 2 else 1.3)
    for x in range(len(LARGE) - 1):
        axis.axvline(x + .5, color="white", lw=1.5)
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.text(.017, .01, "—  профиль не запрашивали", size=9.5, color=MUTED)
    save(fig, "mig-admission")


def occupancy(cases, baseline):
    fig, axes = plt.subplots(3, 2, figsize=(11.1, 6.0))
    fig.subplots_adjust(left=.27, right=.985, bottom=.04, top=.72, wspace=.15, hspace=.65)
    fig.text(.017, .98, "Как планировщики разместили мелкие профили", size=19, weight="bold", va="top")
    fig.text(.017, .887, "Две H100, по восемь адресуемых слотов памяти на карте. Номер слота указан в ячейке.", size=11)
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in (
        (QWEN, "Qwen 3g.40gb"), (ANCHOR, "Исходные пробы на B"),
        (PROBE, "Новые мелкие профили"), (FREE, "Свободный слот памяти"),
    )], loc="upper left", bbox_to_anchor=(.008, .85), ncol=4, frameon=False, fontsize=9.5)
    for y, (scenario, title) in enumerate(SCENARIOS.items()):
        for x, (scheduler, name) in enumerate(SCHEDULERS.items()):
            axis = axes[y, x]
            axis.set_xlim(-.58, 8)
            axis.set_ylim(-.15, 2)
            cells = {node: [FREE] * 8 for node in ("A", "B")}
            for item in baseline[scenario]:
                match = re.fullmatch(r"gpu-\d+-mig-(3g40gb|1g10gb)-\d+-(\d+)", item["device"])
                profile, start = match.groups()
                for slot in range(int(start), int(start) + (4 if profile == "3g40gb" else 1)):
                    cells[item["node"]][slot] = QWEN if item["node"] == "A" else ANCHOR
            runs = cases[scenario, scheduler]
            placement = runs[0]["small"]
            if any(row["small"] != placement for row in runs):
                raise ValueError(f"Different placements for {scenario}, {scheduler}")
            for item in placement:
                for slot in item["slots"]:
                    if cells[item["node"]][slot] != FREE:
                        raise ValueError(f"Overlapping placement in {scenario}")
                    cells[item["node"]][slot] = PROBE
            for index, (node, colors) in enumerate(cells.items()):
                row = 1 - index
                axis.text(-.18, row + .39, node, ha="right", va="center", weight="bold", size=10)
                for slot, color in enumerate(colors):
                    axis.add_patch(Rectangle((slot, row), .92, .78, color=color, linewidth=0))
                    axis.text(slot+.46, row+.39, slot, ha="center", va="center", size=9,
                              color=INK if color == FREE else "white")
            if y == 0:
                axis.set_title(name, loc="left", fontsize=12, weight="bold")
            if x == 0:
                axis.text(-.11, .46, title, transform=axis.transAxes, ha="right", va="center",
                          fontsize=10.4, linespacing=1.4, weight="bold")
            axis.set_axis_off()
    save(fig, "mig-slots")


def consolidation(evidence):
    kai = evidence["kai_scheduler"]
    assert evidence["default_scheduler"]["result"] == "Pending"
    assert kai["replacement"]["node"] == "A" and kai["replacement"]["new_pod"]
    assert kai["full"]["node"] == "B" and kai["full"]["cuda_sm"] == 114
    fig, axis = plt.subplots(figsize=(11.2, 4))
    fig.subplots_adjust(left=.015, right=.985, top=.78, bottom=.02)
    fig.text(.017, .98, "Как KAI освободил целую H100", size=19, weight="bold", va="top")
    fig.text(.017, .863, "Стандартный планировщик оставил запрос full в Pending при исходном размещении.", size=11)
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    axis.set_axis_off()
    for x, heading, cards in (
        (1, "До консолидации", [
            ("A", "Qwen · 3g.40gb", QWEN, ""),
            ("B", "Проба · 1g.10gb", PROBE, "Исходный pod"),
        ]),
        (59, "После консолидации", [
            ("A", "Qwen + проба 1g.10gb", QWEN, "Новый pod · 14 SM"),
            ("B", "Целая H100", "#196958", "Новый запрос · 114 SM"),
        ]),
    ):
        axis.text(x, 92, heading, size=13, weight="bold")
        for idx, (node, workload, color, detail) in enumerate(cards):
            y = 52 - idx*36
            axis.add_patch(FancyBboxPatch((x, y), 39, 28, boxstyle="round,pad=.4,rounding_size=2",
                                         ec="#dce4e7", fc="#f2f6f7"))
            axis.add_patch(Rectangle((x, y+1.5), .7, 25, fc=color, linewidth=0))
            axis.text(x+2, y+19, node, weight="bold", color=color, size=12, va="center")
            axis.text(x+6, y+(18 if detail else 14), workload, size=11, weight="bold", va="center")
            if detail:
                axis.text(x+6, y+8, detail, size=9.5, color=MUTED, va="center")
    axis.annotate("", (57, 48), (42, 48), arrowprops={"arrowstyle": "->", "lw": 2, "color": PROBE})
    axis.text(49.5, 55, "KAI", color=PROBE, weight="bold", ha="center", size=10)
    save(fig, "mig-consolidation")


if __name__ == "__main__":
    runs, initial = read_data()
    success(runs)
    occupancy(runs, initial)
    consolidation(json.loads((DATA / "consolidation.json").read_text()))
