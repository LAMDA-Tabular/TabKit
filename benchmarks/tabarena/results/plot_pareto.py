"""Render time versus Improvability for TabArena-Lite or BeyondArena Quickstart."""

import argparse
import csv
from dataclasses import dataclass
from io import StringIO
from math import dist
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

PARETO_DIR = Path(__file__).resolve().parent
GPU = "RTX PRO 6000"
LITE_PAIR = {"upstream": "Upstream implementations", "tabkit": "TabKit"}
LITE_SOURCES = {
    "published": "Official leaderboard",
    **{key: f"{name} on {GPU}" for key, name in LITE_PAIR.items()},
}
QUICKSTART_SOURCES = {
    "published": "Published by BeyondArena",
    "tabkit": LITE_SOURCES["tabkit"],
}
LITE_UNPUBLISHED = {"EXAONE-Tabular-1.5"}
QUICKSTART_TABKIT_ONLY = ("LightPFN", "Lattice-tiny", "Lattice", "Inpriora")
INK, MUTED, GRID = "#14161a", "#62635f", "#e4e3db"
PURPLE, EDGE, GRAY = "#b07cf0", "#6a4a90", "#c7c6c0"


@dataclass(frozen=True)
class View:
    axis: str
    time: str

    @property
    def title(self):
        return f"Pareto Front, {self.axis.lower()} time"

    @property
    def time_label(self):
        return f"{self.axis} time per 1K samples (s), median over datasets — log scale"

    def scale(self, quickstart):
        # Keep the axes fixed across sources. Fit and end-to-end share a scale.
        if quickstart:
            if self.time == "infer_s_1k":
                return (0.055, 1.75), (0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 1.5)
            return (2.1, 30), (2.5, 3, 4, 5, 7, 10, 15, 20, 25)
        if self.time == "infer_s_1k":
            return (0.0115, 0.61), (0.02, 0.05, 0.1, 0.2, 0.5)
        return (0.15, 6.3), (0.2, 0.3, 0.5, 1, 2, 3, 5)


INFERENCE = View("Inference", "infer_s_1k")
VIEWS = (
    INFERENCE,
    View("End-to-end", "total_s_1k"),
    View("Fit", "fit_s_1k"),
)


def read_points(path, *, quickstart=False):
    sources = QUICKSTART_SOURCES if quickstart else LITE_SOURCES
    groups = {source: {} for source in sources}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            source, model = row["source"], row["model"]
            if source not in groups or model in groups[source]:
                raise ValueError(f"Unknown source or duplicate point: {source}/{model}")
            groups[source][model] = row

    published = groups["published"].keys()
    if not published:
        raise ValueError("No published models in the plot data")
    expected = published | (set(QUICKSTART_TABKIT_ONLY) if quickstart else LITE_UNPUBLISHED)
    for source, rows in groups.items():
        if source != "published" and rows.keys() != expected:
            raise ValueError(f"Unexpected model coverage for {source} in {path}")
    return groups


def coordinates(rows, view, xlim, ylim):
    points = {}
    for model, row in rows.items():
        time, imp = float(row[view.time]), float(row["improvability_pct"])
        if not (xlim[0] < time < xlim[1] and ylim[0] <= imp <= ylim[1]):
            raise ValueError(f"Point outside the shared axes: {model} ({time}, {imp})")
        points[model] = (time, imp)
    return points


def frontier(points):
    """Minimize both coordinates. Coincident models share the same frontier point."""
    best = float("inf")
    result = []
    for time, imp in sorted(set(points.values())):
        if imp < best:
            result.append((time, imp))
            best = imp
    return result


def lite_offsets(view, source, *, paired):
    """Label offsets in points for each panel, leaving the measured coordinates fixed."""
    inference = view == INFERENCE
    offsets = {
        "Causilo-1.5": (9, -9) if inference and source == "published" else (-9, -9),
        "EXAONE-Tabular-1.5": (-9, 25) if paired and source == "upstream" else (-9, 10),
        "Seldon": (-9, -9) if inference and source != "tabkit" else (9, -9),
        "Seldon-Mini": (-9, -9),
    }
    if source == "upstream":
        return {
            **offsets,
            "Inpriora": (9, -20) if view.time == "fit_s_1k" else (-9, -12),
            "Kumo-Medium": (9, 0) if paired else (9, 9),
            "Kumo-Small": (-9, 9) if inference else (9, 16),
            "Lattice": (9, -6) if inference else (21, 6),
        }
    if source == "published":
        return {
            **offsets,
            "Inpriora": (-9, -9),
            "Lattice": (9, 9) if inference else (21, 6),
            "Lattice-tiny": (9, 9) if inference else (9, 14),
            "TabPFN-3.5": (-9, 9) if inference else (9, 9),
            "TabPFN-3.5-Fast": (9, 9) if inference else (0, 20),
        }

    if inference:
        return {
            **offsets,
            "Kumo-Medium": (-12, 6),
            "Kumo-Small": (9, 7),
            "TabPFN-3.5-Fast": (9, 23),
            "Lattice-tiny": (9, 24),
            "Lattice": (-9, -11),
            "TabPFN-3.5": (9, -8),
        }
    return {
        **offsets,
        "Inpriora": (9, 18),
        "Kumo-Medium": (-9, -9),
        "Lattice-tiny": (9, 14),
        "TabPFN-3.5-Fast": (8, 20),
    }


def quickstart_offsets(view, source):
    inference = view == INFERENCE
    if source == "published":
        return {
            "Causilo-1.5": (-9, -11),
            "EXAONE-Tabular-1.5": (9, 0) if inference else (9, 14),
            "Kumo-Large": (9, 1),
            "Kumo-Medium": (-9, 1) if inference else (9, 1),
            "Kumo-Small": (9, 0) if inference else (9, 21),
            "LightPFN-2": (9, 11),
            "Seldon": (-9, -10),
            "Seldon-Mini": (-9, -10) if inference else (0, -19),
            "TabPFN-3.5": (-9, 9) if inference else (-9, 14),
            "TabPFN-3.5-Fast": (9, 10) if inference else (9, 26),
        }
    return {
        "Causilo-1.5": (9, -11),
        "Inpriora": (9, 10) if inference else (9, -6),
        "Kumo-Large": (-9, -11) if inference else (-11, -5),
        "Kumo-Medium": (-34, 3) if inference else (-9, -5),
        "Kumo-Small": (4, 11) if inference else (-9, -11),
        "Lattice": (9, -5),
        "LightPFN-2": (9, -16),
        "Seldon": (-9, -11) if inference else (10, -6),
        "Seldon-Mini": (-9, -11) if inference else (9, 10),
        "TabPFN-3.5": (22, 14) if inference else (9, 16),
        "TabPFN-3.5-Fast": (9, 10) if inference else (9, 16),
    }


def draw_model_label(ax, model, point, offset, *, on_front, marker_size, label_size):
    dx, dy = offset
    align = "center" if dx == 0 else "left" if dx > 0 else "right"
    # Connect displaced labels at the edge nearest their marker.
    leader = None
    if max(abs(dx), abs(dy)) >= 16:
        anchor = {"left": 0, "center": 0.5, "right": 1}[align]
        leader = {
            "arrowstyle": "-",
            "color": "#93958e",
            "lw": 0.7,
            "relpos": (anchor, 0.5),
            "shrinkA": 1.2,
            "shrinkB": marker_size / 2 + 1,
        }
    ax.annotate(
        model,
        point,
        xytext=offset,
        textcoords="offset points",
        arrowprops=leader,
        ha=align,
        va="center",
        size=label_size if on_front else label_size - 1.5,
        color="#7739b8" if on_front else MUTED,
        weight="bold" if on_front else "medium",
        bbox={"fc": "white", "ec": "none", "pad": 0.65},
        zorder=4,
    )


def add_optimal_arrow(ax):
    ax.annotate(
        "",
        xy=(10, 10),
        xytext=(55, 55),
        xycoords="axes points",
        arrowprops={
            "arrowstyle": "simple,head_length=1.4,head_width=1.65,tail_width=1.06",
            "color": "#228b22",
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.annotate(
        "Optimal",
        (37, 37),
        xycoords="axes points",
        rotation=45,
        ha="center",
        va="center",
        weight="heavy",
        size=9,
        color="white",
    )


def draw_panel(ax, source, rows, view, *, quickstart=False, side=None):
    limits, ticks = view.scale(quickstart)
    ylim = (7, 17) if quickstart else (0, 18)
    points = coordinates(rows, view, limits, ylim)
    paired = side is not None
    offsets = (
        quickstart_offsets(view, source)
        if quickstart
        else lite_offsets(view, source, paired=paired)
    )
    default_offset = (9, 10) if quickstart else (9, 9)
    label_size = 12.6 if paired and not quickstart else 11.3
    ax.set_xscale("log")
    ax.set_xlim(limits)
    ax.set_ylim(ylim)
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(8, 17, 2) if quickstart else range(0, 19, 3))
    if not paired:
        ax.set_xlabel(view.time_label, labelpad=9)
    if side != "right":
        ax.set_ylabel("Improvability (%) — lower is better", labelpad=10)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10.8)
    ax.grid(color=GRID, lw=0.75)
    ax.set_axisbelow(True)

    front = frontier(points)
    x, y = zip(*front)
    ax.step(
        [x[0], *x, limits[1]],
        [ylim[1], *y, y[-1]],
        where="post",
        color=INK,
        lw=1.3,
        alpha=0.85,
        dashes=(5.5, 4),
    )
    # Shrink close markers in display space without shifting their measured coordinates.
    positions = {p: ax.transData.transform(p) * 72 / ax.figure.dpi for p in points.values()}
    for model, point in points.items():
        on = point in front
        gap = min(
            (dist(positions[point], pos) for other, pos in positions.items() if other != point),
            default=float("inf"),
        )
        marker_size = min(11.2 if on else 8.3, max(4.5, gap - 1.5))
        ax.plot(
            *point,
            "o",
            ms=marker_size,
            mfc=PURPLE if on else GRAY,
            mec=EDGE if on else "none",
            mew=0.95,
            zorder=3,
        )
        draw_model_label(
            ax,
            model,
            point,
            offsets.get(model, default_offset),
            on_front=on,
            marker_size=marker_size,
            label_size=label_size,
        )

    add_optimal_arrow(ax)
    return sum(point in front for point in points.values())


def save_svg(fig, title, output):
    # Keep SVG diffs stable across redraws and retain selectable model names.
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Title": title})
    output.write_text(svg.getvalue().replace(" \n", "\n"), encoding="utf-8")


def draw_lite(source, rows, view, output):
    fig = Figure(figsize=(840 / 72, 437 / 72))
    ax = fig.add_axes((59 / 840, 54 / 437, 758 / 840, 314 / 437))
    fig.text(59 / 840, 411 / 437, view.title, size=20, weight="heavy", va="center")
    fig.text(
        59 / 840,
        388 / 437,
        f"TabArena-Lite   ·   {LITE_SOURCES[source]}   ·   51 datasets",
        size=11.7,
        weight="semibold",
        color=MUTED,
        va="center",
    )
    draw_panel(ax, source, rows, view)
    save_svg(fig, f"TabArena-Lite · {view.title} · {LITE_SOURCES[source]}", output)


def draw_comparison(groups, view, output, *, quickstart=False):
    sources = QUICKSTART_SOURCES if quickstart else LITE_PAIR
    subtitle = (
        "BeyondArena Quickstart   ·   40 datasets"
        if quickstart
        else f"TabArena-Lite   ·   51 datasets   ·   {GPU}"
    )
    width, height = 1080, 480
    bottom = 76 if quickstart else 54
    fig = Figure(figsize=(width / 72, height / 72))
    fig.text(59 / width, 454 / height, view.title, size=21, weight="heavy", va="center")
    fig.text(
        59 / width, 431 / height, subtitle, size=12, weight="semibold", color=MUTED, va="center"
    )
    for (side, left), (source, title) in zip(
        (("left", 59), ("right", 587)), sources.items(), strict=True
    ):
        ax = fig.add_axes((left / width, bottom / height, 470 / width, (378 - bottom) / height))
        rows = groups[source]
        if quickstart:
            rows = {name: row for name, row in rows.items() if name != "TabICLv2"}
        count = draw_panel(ax, source, rows, view, quickstart=quickstart, side=side)
        ax.set_title(title, loc="left", size=14, weight="bold", pad=10)
        ax.set_title(
            f"{count} of {len(rows)} on the front", loc="right", size=11, color=MUTED, pad=10
        )
    fig.text(0.5, (bottom - 38) / height, view.time_label, ha="center", size=12, weight="bold")
    if quickstart:
        *missing, last = QUICKSTART_TABKIT_ONLY
        fig.text(
            0.5,
            14 / height,
            f"The BeyondArena snapshot has no results for {', '.join(missing)}, or {last}.",
            ha="center",
            size=10.5,
            color=MUTED,
        )
    save_svg(fig, f"{subtitle} · {view.title} · {' and '.join(sources.values())}", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("tabarena-lite", "beyondarena-quickstart"), default="tabarena-lite"
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    quickstart = args.suite == "beyondarena-quickstart"
    directory = PARETO_DIR / args.suite
    groups = read_points(args.input or directory / "points.csv", quickstart=quickstart)
    output = args.output_dir or directory
    output.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Lato", "Arial", "DejaVu Sans"],
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelweight": "bold",
            "axes.labelsize": 12,
            "axes.edgecolor": GRID,
            "lines.scale_dashes": False,
            "svg.fonttype": "none",
            "svg.hashsalt": args.suite,
        }
    ):
        if not quickstart:
            draw_comparison(groups, INFERENCE, output / "inference-comparison.svg")
        for view in VIEWS:
            if quickstart:
                draw_comparison(groups, view, output / f"{view.axis.lower()}.svg", quickstart=True)
            else:
                for source, rows in groups.items():
                    draw_lite(source, rows, view, output / f"{source}-{view.axis.lower()}.svg")


if __name__ == "__main__":
    main()
