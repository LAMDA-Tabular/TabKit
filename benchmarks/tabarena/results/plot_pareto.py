"""Compare benchmark quality, inference time and model size."""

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
LITE_TASKS = {"classification": 38, "regression": 13}
LITE_ADDITIONAL_PAIRS = {"EXAONE-Tabular-1.5", "RefineICL-2"}
LITE_TABKIT_ONLY = {"FirePFN"}
QUICKSTART_TABKIT_ONLY = ("LightPFN", "Lattice-tiny", "Lattice", "Inpriora")
INK, MUTED, GRID = "#14161a", "#555c64", "#e6e8eb"
PURPLE, EDGE, GRAY = "#b07cf0", "#6a4a90", "#acb1b8"


@dataclass(frozen=True)
class View:
    axis: str
    x_metric: str
    y_metric: str = "improvability_pct"

    @property
    def inference_on_y(self):
        return self.y_metric == "infer_s_1k"

    @property
    def title(self):
        if self.x_metric == "parameters_x_members_m":
            return "Inference time vs. parameter count × ensemble size"
        if self.inference_on_y:
            return "Inference time vs. parameter count"
        if self.x_metric == "parameters_m":
            return "Pareto Front, parameter count"
        return f"Pareto Front, {self.axis.lower()} time"

    @property
    def xlabel(self):
        if self.x_metric == "parameters_x_members_m":
            return "Parameters × ensemble members, mean across datasets — log scale"
        if self.x_metric == "parameters_m":
            return "Mean parameters per model (millions) — log scale"
        return f"{self.axis} time per 1K samples (s), median over datasets — log scale"

    def scale(self, quickstart):
        if self.x_metric == "parameters_x_members_m":
            return (10, 15000), (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
        if self.x_metric == "parameters_m":
            return (3.2, 810), (5, 10, 20, 30, 50, 100, 200, 300, 500)
        # Keep the axes fixed across sources. Fit and end-to-end share a scale.
        if quickstart:
            if self.x_metric == "infer_s_1k":
                return (0.055, 1.75), (0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 1.5)
            return (2.1, 30), (2.5, 3, 4, 5, 7, 10, 15, 20, 25)
        if self.x_metric == "infer_s_1k":
            return (0.0115, 0.61), (0.02, 0.05, 0.1, 0.2, 0.5)
        return (0.15, 6.3), (0.2, 0.3, 0.5, 1, 2, 3, 5)


PARAMETERS = View("Parameters", "parameters_m")
INFERENCE = View("Inference", "infer_s_1k")
FIT = View("Fit", "fit_s_1k")
SIZE_INFERENCE = View(PARAMETERS.axis, PARAMETERS.x_metric, INFERENCE.x_metric)
ENSEMBLE_INFERENCE = View("Ensemble", "parameters_x_members_m", INFERENCE.x_metric)
VIEWS = (
    INFERENCE,
    View("End-to-end", "total_s_1k"),
    FIT,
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
    # Each panel requires complete suite coverage. FirePFN's upstream run has 38/51 splits.
    if quickstart:
        expected = {"tabkit": published | set(QUICKSTART_TABKIT_ONLY)}
    else:
        paired = published | LITE_ADDITIONAL_PAIRS
        expected = {"upstream": paired, "tabkit": paired | LITE_TABKIT_ONLY}
    for source, models in expected.items():
        if groups[source].keys() != models:
            raise ValueError(f"Unexpected model coverage for {source} in {path}")
    return groups


def parameter_groups(groups, path):
    """Compute the product per task before averaging over the 51 Lite datasets."""
    counts = {}
    denominator = sum(LITE_TASKS.values()) * 1e6
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            if model in counts:
                raise ValueError(f"Duplicate parameter counts for {model} in {path}")
            parameters = ensemble = 0
            for task, datasets in LITE_TASKS.items():
                size, members = int(row[task]), int(row[f"{task}_members"])
                if size <= 0 or members <= 0:
                    raise ValueError(f"Invalid {task} parameter or member count for {model}")
                parameters += datasets * size
                ensemble += datasets * size * members
            counts[model] = {
                PARAMETERS.x_metric: parameters / denominator,
                ENSEMBLE_INFERENCE.x_metric: ensemble / denominator,
            }
    missing = groups["tabkit"].keys() - counts.keys()
    if missing:
        raise ValueError(f"Missing parameter counts in {path} for {', '.join(sorted(missing))}")
    return {
        source: {model: {**row, **counts[model]} for model, row in groups[source].items()}
        for source in LITE_PAIR
    }


def coordinates(rows, view, xlim, ylim):
    points = {}
    for model, row in rows.items():
        x, y = float(row[view.x_metric]), float(row[view.y_metric])
        if not (xlim[0] < x < xlim[1] and ylim[0] <= y <= ylim[1]):
            raise ValueError(f"Point outside the shared axes: {model} ({x}, {y})")
        points[model] = (x, y)
    return points


def frontier(points):
    """Minimize both coordinates. Coincident models share the same frontier point."""
    best = float("inf")
    result = []
    for x, y in sorted(set(points.values())):
        if y < best:
            result.append((x, y))
            best = y
    return result


def lite_offsets(view, source, *, paired=False):
    """Label offsets in points (dx, dy[, horizontal alignment])."""
    if view == ENSEMBLE_INFERENCE:
        return {
            "Causilo-1.5": (-8, -4),
            "EXAONE-Tabular-1.5": (-8, 11) if source == "upstream" else (-8, 0),
            "FirePFN": (-8, 6),
            "Inpriora": (-8, 0),
            "Kumo-Medium": (8, 4) if source == "upstream" else (-8, 5),
            "Kumo-Small": (-8, 0),
            "Lattice": (8, -3) if source == "upstream" else (8, -4),
            "Lattice-tiny": (-8, 0),
            "RefineICL-2": (-8, 1) if source == "upstream" else (-8, 5),
            "Seldon-Mini": (0, -14),
            "TabICLv2": (-8, 0),
            "TabPFN-3.5": (-8, 1) if source == "upstream" else (8, 0),
            "TabPFN-3.5-Fast": (8, 5),
        }
    if view == SIZE_INFERENCE:
        return {
            "EXAONE-Tabular-1.5": (-8, 11) if source == "upstream" else (-8, 0),
            "Inpriora": (-8, 0),
            "Kumo-Large": (-8, 0),
            "Kumo-Medium": (8, -3) if source == "upstream" else (8, -6),
            "Kumo-Small": (-8, 0),
            "Lattice": (7, -3) if source == "upstream" else (-8, 2),
            "Lattice-tiny": (0, 13) if source == "upstream" else (-8, 4),
            "LightPFN-2": (8, 0) if source == "upstream" else (-8, 3),
            "RefineICL-2": (-8, -2) if source == "upstream" else (-8, 4),
            "Seldon-Mini": (8, -3),
            "TabICLv2": (-8, 0),
            "TabPFN-3.5": (8, 5) if source == "upstream" else (8, 0),
        }
    if view == PARAMETERS:
        return {
            "Causilo-1.5": (0, -15),
            "EXAONE-Tabular-1.5": (7, 6),
            "Inpriora": (-7, -6),
            "Kumo-Large": (-8, -7),
            "Kumo-Medium": (-8, -8),
            "Kumo-Small": (-7, 5),
            "Lattice": (6, 9),
            "Lattice-tiny": (8, 11),
            "LightPFN": (8, 10),
            "LightPFN-2": (-7, -2),
            "RefineICL-2": (-8, 6),
            "Seldon": (7, -6),
            "Seldon-Mini": (-8, -10),
            "TabICLv2": (7, 2),
            "TabPFN-3.5": (7, 1),
            "TabPFN-3.5-Fast": (7, 5),
        }
    inference = view == INFERENCE
    offsets = {
        "Causilo-1.5": (-8, -10),
        "EXAONE-Tabular-1.5": (-7, 0),
        "Seldon": (-8, -10),
        "Seldon-Mini": (-8, -10),
    }
    if source == "published":
        return {
            **offsets,
            "Causilo-1.5": (8, -10) if inference else (-8, -10),
            "Inpriora": (-8, -10),
            "Kumo-Small": (7, 0) if inference else (0, -14),
            "Lattice": (7, 0) if inference else (6, 10),
            "Seldon": (-8, -10) if inference else (7, 0),
            "TabPFN-3.5": (-7, 0) if inference else (7, 0),
            "TabPFN-3.5-Fast": (7, 0) if inference else (0, 14),
        }
    if source == "upstream":
        if inference:
            return {
                **offsets,
                "EXAONE-Tabular-1.5": (0, 15),
                "Inpriora": (-8, -10),
                "Kumo-Medium": (7, -6),
                "Kumo-Small": (-6, 6),
                "Lattice": (6, -6),
                "RefineICL-2": (7, 5),
                "TabPFN-3.5-Fast": (7, 4),
            }
        offsets = {
            **offsets,
            "Inpriora": (7, 7) if view == FIT else (-8, -10),
            "Kumo-Small": (-7, 1) if view == FIT else (5, 13),
            "Lattice": (-6, -9),
            "RefineICL-2": (7, 6),
            "Seldon": (8, -10),
            "TabPFN-3.5": (7, -5),
        }
        if paired:
            offsets.update({
                "Kumo-Medium": (7, 6),
                "Kumo-Small": (-7, 2) if view == FIT else (8, 7),
                "TabPFN-3.5-Fast": (7, 15),
            })
        return offsets
    offsets.update({"EXAONE-Tabular-1.5": (-7, 7), "RefineICL-2": (8, 11), "Lattice": (7, 9)})
    if inference:
        return {
            **offsets,
            "Inpriora": (7, 5),
            "Kumo-Medium": (7, 2),
            "Kumo-Small": (0, -15),
            "Lattice-tiny": (7, 5),
            "Seldon-Mini": (-24, -15, "center"),
            "TabPFN-3.5": (7, -5),
            "TabPFN-3.5-Fast": (5, 13, "center"),
        }
    return {
        **offsets,
        "Inpriora": (-8, -7),
        "Kumo-Medium": (-8, -10),
        "Kumo-Small": (-12, -15, "center") if paired and view == FIT else (0, -14),
        "Lattice-tiny": (7, 6),
        "Seldon": (-8, -13) if paired else (-8, -10),
        "TabPFN-3.5-Fast": (0, 13),
    }


def quickstart_offsets(view, source):
    inference = view == INFERENCE
    if source == "published":
        return {
            "Causilo-1.5": (-8, -10),
            "EXAONE-Tabular-1.5": (7, 6) if inference else (6, 9),
            "Kumo-Medium": (7, -5) if inference else (7, -2),
            "Kumo-Small": (7, 0) if inference else (7, 5),
            "Seldon": (-8, -10) if inference else (7, -7),
            "Seldon-Mini": (-8, -10) if inference else (-6, -12, "center"),
            "TabPFN-3.5": (-7, 8),
            "TabPFN-3.5-Fast": (7, 4) if inference else (7, 12),
        }
    return {
        "Causilo-1.5": (8, -10),
        "EXAONE-Tabular-1.5": (7, 2),
        "Inpriora": (7, -3),
        "Kumo-Large": (-8, -10),
        "Kumo-Medium": (7, 6) if inference else (-8, -10),
        "Kumo-Small": (8, 10) if inference else (-8, -10),
        "Lattice-tiny": (7, 0) if inference else (5, 11),
        "LightPFN-2": (0, 13) if inference else (7, -2),
        "Seldon": (-8, -10) if inference else (7, -3),
        "Seldon-Mini": (-18, -14, "center") if inference else (7, 3),
        "TabPFN-3.5": (7, 4),
        "TabPFN-3.5-Fast": (6, 7) if inference else (7, 3),
    }


def draw_model_label(ax, model, point, dx, dy, ha=None, *, on_front, label_size):
    if ha is None:
        ha = "center" if dx == 0 else "left" if dx > 0 else "right"
    ax.annotate(
        model,
        point,
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va="center",
        size=label_size,
        color="#7035ad" if on_front else MUTED,
        weight="bold" if on_front else "medium",
        bbox={"fc": "white", "ec": "none", "pad": 0.5},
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
    if view.inference_on_y:
        ylim = (0.013, 0.55)
        ylabel = "Median inference time (s/1k) — log scale"
    else:
        ylim = (7, 17) if quickstart else (0, 18)
        ylabel = "Improvability (%) — lower is better"
    points = coordinates(rows, view, limits, ylim)
    paired = side is not None
    offsets = quickstart_offsets(view, source) if quickstart else lite_offsets(view, source, paired=paired)
    front_size, other_size = (12.6, 9.6) if paired and not quickstart else (11.3, 9.0)
    ax.set_xscale("log")
    ax.set_xlim(limits)
    ax.set_ylim(ylim)
    if view == ENSEMBLE_INFERENCE:
        ax.set_xticks(ticks, [f"{x:g}M" if x < 1000 else f"{x / 1000:g}B" for x in ticks])
    else:
        ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    if view.inference_on_y:
        ticks = (0.015, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5)
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{y:g}" for y in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_yticks(range(8, 17, 2) if quickstart else range(0, 19, 3))
    if not paired:
        ax.set_xlabel(view.xlabel, labelpad=9)
    if side != "right":
        ax.set_ylabel(ylabel, labelpad=10)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10.8)
    ax.grid(color=GRID, lw=0.75)
    ax.set_axisbelow(True)

    if view.inference_on_y:
        fill, edge = (PURPLE, EDGE) if source == "tabkit" else ("#8497ad", "#445970")
        for model, point in points.items():
            ax.plot(*point, "o", ms=7.6, mfc=fill, mec=edge, mew=0.85, zorder=3)
            draw_model_label(
                ax, model, point, *offsets.get(model, (8, 0)), on_front=False, label_size=10.5
            )
        return None

    front = frontier(points)
    x, y = zip(*front)
    ax.step(
        [x[0], *x, limits[1]],
        [ylim[1], *y, y[-1]],
        where="post",
        color=INK,
        lw=1.15,
        alpha=0.75,
        dashes=(5, 3.5),
    )
    # Shrink close markers in display space without shifting their measured coordinates.
    positions = {p: ax.transData.transform(p) * 72 / ax.figure.dpi for p in points.values()}
    for model, point in points.items():
        on = point in front
        gap = min(
            (dist(positions[point], pos) for other, pos in positions.items() if other != point),
            default=float("inf"),
        )
        marker_size = min(10.8 if on else 7.2, max(4.5, gap - 1.5))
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
            *offsets.get(model, (8, 10) if on else (7, 0)),
            on_front=on,
            label_size=front_size if on else other_size,
        )

    add_optimal_arrow(ax)
    return sum(point in front for point in points.values())


def save_svg(fig, title, output):
    # Keep SVG diffs stable across redraws and retain selectable model names.
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Title": title})
    output.write_text(svg.getvalue().replace(" \n", "\n"), encoding="utf-8")


def draw_lite(source, rows, view, output):
    width, height = 840, 475
    fig = Figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((59 / width, 54 / height, 758 / width, (height - 123) / height))
    fig.text(59 / width, 1 - 26 / height, view.title, size=20, weight="heavy", va="center")
    fig.text(
        59 / width,
        1 - 49 / height,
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
    if view.inference_on_y:
        subtitle += "   ·   Median seconds per 1,000 test rows   ·   Lower is faster"
    if view == PARAMETERS:
        subtitle = "TabArena-Lite   ·   38 classification and 13 regression datasets   ·   Shared weights counted once"
    width, height = 1080, 516 if quickstart else 538
    bottom = 76
    fig = Figure(figsize=(width / 72, height / 72))
    fig.text(59 / width, 1 - 26 / height, view.title, size=21, weight="heavy", va="center")
    fig.text(
        59 / width, 1 - 49 / height, subtitle, size=12, weight="semibold", color=MUTED, va="center"
    )
    for (side, left), (source, title) in zip(
        (("left", 59), ("right", 587)), sources.items(), strict=True
    ):
        ax = fig.add_axes((left / width, bottom / height, 470 / width, (height - 102 - bottom) / height))
        rows = groups[source]
        if quickstart:
            rows = {name: row for name, row in rows.items() if name != "TabICLv2"}
        count = draw_panel(ax, source, rows, view, quickstart=quickstart, side=side)
        ax.set_title(title, loc="left", size=14, weight="bold", pad=10)
        if count is not None:
            ax.set_title(
                f"{count} of {len(rows)} on the front", loc="right", size=11, color=MUTED, pad=10
            )
    fig.text(0.5, (bottom - 38) / height, view.xlabel, ha="center", size=12, weight="bold")
    if quickstart:
        *missing, last = QUICKSTART_TABKIT_ONLY
        note = f"The BeyondArena snapshot has no results for {', '.join(missing)}, or {last}."
    else:
        note = "FirePFN appears only in the TabKit panel because its upstream adapter covers 38 of 51 datasets."
    fig.text(0.5, 14 / height, note, ha="center", size=10.5, color=MUTED)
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
    points = args.input or directory / "points.csv"
    groups = read_points(points, quickstart=quickstart)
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
            parameters = points.with_name("parameters.csv")
            sizes = parameter_groups(groups, parameters if parameters.exists() else directory / "parameters.csv")
            draw_comparison(sizes, PARAMETERS, output / "parameters-comparison.svg")
            draw_comparison(sizes, SIZE_INFERENCE, output / "parameters-inference.svg")
            draw_comparison(sizes, ENSEMBLE_INFERENCE, output / "parameters-ensemble-inference.svg")
        for view in VIEWS:
            if quickstart:
                draw_comparison(groups, view, output / f"{view.axis.lower()}.svg", quickstart=True)
            else:
                draw_comparison(groups, view, output / f"{view.axis.lower()}-comparison.svg")
                for source, rows in groups.items():
                    draw_lite(source, rows, view, output / f"{source}-{view.axis.lower()}.svg")


if __name__ == "__main__":
    main()
