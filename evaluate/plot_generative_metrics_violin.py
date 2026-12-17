"""
Violin figure replacing the MolGPT comparison table.

Three panels, one per metric (validity, novelty, uniqueness). Each panel is
split into a block half and a MolGPT half, with significance bars above.

The block half carries two arms: the published MCTS campaign and the same
campaign with the tree removed (the rollout policy alone, same fragment
library, same per-run budget, same score threshold). That pair is what
separates the contribution of the search from the contribution of the block
vocabulary, which neither arm alone can show.

    python evaluate/plot_generative_metrics_violin.py \
        --mcts-metrics ../smiles_blocks/reports/mcts_threshold_metrics.csv \
        --out figures/generative_metrics_violin

Data
----
MolGPT: the per-seed `*_metrics.json` sidecars under replicate_metrics/, which
carry integer counts (n_valid, n_unique, n_novel, n_requested) so every metric
is re-derivable at full precision. 20 seeds for each of canonical, randomized
(aug_prob 0.5) and selected.

Block arms: the per-seed CSV written by
smiles_blocks/jobs_scripts/aggregate_mcts_threshold_metrics.py, over 20 seeded
replicates of each arm, keyed by its `arm` column. All use the same canonical
reference (1,577,768 molecules from datasets/molgpt_classic.csv), which is what
makes novelty comparable at all.

The block half of the VALIDITY panel is deliberately empty, for both arms.
Validity is definitional here: an assembly that does not parse scores 0 and can
never be collected, so collected molecules parse at rate 1.0 by construction,
and MolGPT's denominator (batch_size * gen_iter) has no analogue -- applied to
the published campaign it returns 1.038, above 1. Drawing a violin at 1.0 there
would assert an advantage that was never measured.

Note on house style: the project convention is titles, axis labels and a legend
only, with statistics in the caption. The significance bars here are a
deliberate, single-figure exception; the exact Holm-corrected p-values are
still written to a companion CSV so the stars are not the only record.

A panel's y-axis is broken when the block band and the MolGPT band are more
than two MolGPT spreads apart, which otherwise flattens the MolGPT contrasts
into a single line. The two segments then carry DIFFERENT scales, and any
caption must say so.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

# Palette from evaluate/plot_properties.py, so this figure reads with the set.
COLORS = {
    "block MCTS": "#9467bd",
    "block random": "#c5b0d5",
    "canonical": "#ff7f0e",
    "randomized": "#8c564b",
    "selected": "#d62728",
}
PRETTY = {
    "block MCTS": "block MCTS",
    "block random": "block random policy",
    "canonical": "canonical SMILES",
    "randomized": "canonical + randomization",
    "selected": "selected SMILES",
}
MOLGPT_ORDER = ["canonical", "randomized", "selected"]
# The two block arms, in the order they appear in the left half of each panel.
# selected_random is selected_mcts with the tree removed and nothing else
# changed, so it isolates what the search itself contributes.
MCTS_ORDER = ["block MCTS", "block random"]
ARM_TO_CONDITION = {"selected_mcts": "block MCTS", "selected_random": "block random"}

# Panels, in the order asked for.
METRICS = [
    ("validity", "Validity"),
    ("novelty", "Novelty"),
    ("unique", "Uniqueness"),
]


def load_molgpt(directory: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*_metrics.json"))):
        data = json.load(open(path))
        condition = data.get("condition")
        seed = data.get("seed")
        if not condition or seed is None:
            # Seeds 1-3 predate the condition/seed fields; recover both from the name.
            match = re.match(r"gen_rep_(.+)_s(\d+)", data.get("csv_name", ""))
            if not match:
                continue
            condition = condition or match.group(1)
            seed = seed if seed is not None else int(match.group(2))
        rows.append(
            {
                "condition": condition,
                "seed": int(seed),
                "validity": data["validity"],
                "unique": data["unique"],
                "novelty": data["novelty"],
            }
        )
    frame = pd.DataFrame(rows)
    return frame[frame.condition.isin(MOLGPT_ORDER)].reset_index(drop=True)


def load_mcts(path: str | None) -> pd.DataFrame:
    if not path or not os.path.isfile(path):
        return pd.DataFrame(columns=["condition", "seed", "validity", "unique", "novelty"])
    frame = pd.read_csv(path)
    # Older runs of the aggregator wrote a single arm and no arm column.
    arms = frame["arm"] if "arm" in frame.columns else pd.Series("selected_mcts", index=frame.index)
    condition = arms.map(ARM_TO_CONDITION)
    unknown = sorted(set(arms[condition.isna()]))
    if unknown:
        print(f"NOTE: ignoring MCTS arms with no panel slot: {unknown}")
    out = pd.DataFrame(
        {
            "condition": condition,
            "seed": frame["seed"],
            "validity": np.nan,  # definitional, see module docstring
            "unique": frame["uniqueness"],
            "novelty": frame["novelty"],
        }
    )
    return out[out.condition.notna()].reset_index(drop=True)


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min((len(pvalues) - rank) * pvalues[index], 1.0))
        adjusted[index] = running
    return list(adjusted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate-metrics", default="replicate_metrics")
    parser.add_argument("--mcts-metrics", default="../smiles_blocks/reports/mcts_threshold_metrics.csv")
    parser.add_argument("--out", default="figures/generative_metrics_violin")
    args = parser.parse_args(argv)

    molgpt = load_molgpt(args.replicate_metrics)
    mcts = load_mcts(args.mcts_metrics)
    data = pd.concat([mcts, molgpt], ignore_index=True)

    counts = data.groupby("condition").size().to_dict()
    print("conditions loaded:", counts)
    if mcts.empty:
        print("NOTE: no MCTS metrics found -- its halves will be drawn empty.")

    # ---- statistics -------------------------------------------------------
    # Within-MolGPT contrasts on every metric, plus MCTS vs selected on the two
    # metrics the MCTS can contribute to. Holm over the whole family.
    contrasts = []
    for metric, _ in METRICS:
        pairs = [("canonical", "randomized"), ("randomized", "selected"),
                 ("canonical", "selected")]
        if metric != "validity" and not mcts.empty:
            # What the search buys inside the block method, then the block
            # method against the strongest MolGPT arm.
            pairs.append(("block MCTS", "block random"))
            pairs.append(("block MCTS", "selected"))
        for a, b in pairs:
            xa = data[(data.condition == a)][metric].dropna().to_numpy()
            xb = data[(data.condition == b)][metric].dropna().to_numpy()
            if len(xa) < 2 or len(xb) < 2:
                continue
            t, p = stats.ttest_ind(xa, xb, equal_var=False)
            contrasts.append({"metric": metric, "a": a, "b": b,
                              "mean_a": xa.mean(), "mean_b": xb.mean(),
                              "diff": xa.mean() - xb.mean(), "t": t, "p": p,
                              "n_a": len(xa), "n_b": len(xb)})
    stats_frame = pd.DataFrame(contrasts)
    if not stats_frame.empty:
        stats_frame["p_holm"] = holm(stats_frame["p"].tolist())
        stats_frame["stars"] = stats_frame["p_holm"].map(stars)

    # ---- figure -----------------------------------------------------------
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # x positions: MCTS alone on the left, a gap, then the three MolGPT arms.
    positions = {"block MCTS": 0.0, "block random": 1.0,
                 "canonical": 2.6, "randomized": 3.6, "selected": 4.6}
    divider = 1.8
    order = MCTS_ORDER + MOLGPT_ORDER

    fig = plt.figure(figsize=(9.6, 4.0))
    grid = fig.add_gridspec(2, 3, height_ratios=[2.0, 1.0], hspace=0.10, wspace=0.30)

    def draw_violins(ax, vals):
        for condition in order:
            values = vals.get(condition)
            if values is None or len(values) < 2:
                continue
            parts = ax.violinplot(values, positions=[positions[condition]],
                                  widths=0.8, showextrema=False, showmedians=True)
            for body in parts["bodies"]:
                body.set_facecolor(COLORS[condition])
                body.set_edgecolor(COLORS[condition])
                body.set_alpha(0.55)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(1.0)
            jitter = np.random.default_rng(0).normal(0, 0.045, len(values))
            ax.scatter(positions[condition] + jitter, values, s=3.5, color="black",
                       alpha=0.55, linewidths=0, zorder=3)
        ax.axvline(divider, color="0.75", linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
        ax.set_xlim(-0.65, 5.25)

    bottom_axes = []
    for column, (metric, title) in enumerate(METRICS):
        vals = {c: data[data.condition == c][metric].dropna().to_numpy() for c in order}
        molgpt_pool = np.concatenate([vals[c] for c in MOLGPT_ORDER if len(vals[c]) > 1])
        mcts_parts = [vals[c] for c in MCTS_ORDER if len(vals[c]) > 1]
        mcts_pool = np.concatenate(mcts_parts) if mcts_parts else np.array([])

        # Break the axis only when the MCTS band sits so far from the MolGPT band
        # that a shared scale would flatten the MolGPT contrasts this figure is
        # about. The gap can open in either direction, so test both.
        split = None
        if len(mcts_pool) > 1:
            molgpt_span = molgpt_pool.max() - molgpt_pool.min()
            if mcts_pool.max() < molgpt_pool.min():
                gap, split = molgpt_pool.min() - mcts_pool.max(), ("mcts", "molgpt")
            elif mcts_pool.min() > molgpt_pool.max():
                gap, split = mcts_pool.min() - molgpt_pool.max(), ("molgpt", "mcts")
            if split is not None and gap <= 2.0 * molgpt_span:
                split = None

        pools = {"mcts": mcts_pool, "molgpt": molgpt_pool}
        if split is None:
            ax_top = fig.add_subplot(grid[:, column])
            panel_axes = [ax_top]
            shown = np.concatenate([v for v in vals.values() if len(v) > 1])
            ax_top.set_ylim(shown.min() - (shown.max() - shown.min() or 1.0) * 0.10,
                            shown.max())
            data_top = shown
        else:
            ax_top = fig.add_subplot(grid[0, column])
            ax_bot = fig.add_subplot(grid[1, column], sharex=ax_top)
            panel_axes = [ax_top, ax_bot]
            upper, lower = pools[split[1]], pools[split[0]]
            for ax, pool in ((ax_top, upper), (ax_bot, lower)):
                pad = (pool.max() - pool.min() or 1.0) * 0.35
                ax.set_ylim(pool.min() - pad, pool.max() + pad)
            # Diagonal break marks on the two facing spines.
            ax_top.spines["bottom"].set_visible(False)
            ax_bot.spines["top"].set_visible(False)
            ax_top.tick_params(labelbottom=False, bottom=False)
            kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=5, linestyle="none",
                      color="0.35", mec="0.35", mew=0.9, clip_on=False)
            ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **kw)
            ax_bot.plot([0, 1], [1, 1], transform=ax_bot.transAxes, **kw)
            data_top = upper

        for ax in panel_axes:
            draw_violins(ax, vals)
        ax_top.set_title(title, fontsize=9.5, fontweight="bold")

        ax_labels = panel_axes[-1]
        bottom_axes.append(ax_labels)
        labels = ["MCTS", "random", "canon.", "+rand.", "selected"]
        if metric == "validity" and not mcts.empty:
            # Keep the MCTS slot visible but empty, rather than silently absent.
            labels[0], labels[1] = "MCTS\n(n/a)", "random\n(n/a)"
        ax_labels.set_xticks([positions[c] for c in order])
        ax_labels.set_xticklabels(labels, fontsize=6.8)

        # Significance bars, all in the top axis so a broken panel keeps one
        # stack, stacked by span so long bars sit above short ones.
        panel = stats_frame[stats_frame.metric == metric] if not stats_frame.empty else pd.DataFrame()
        if len(panel):
            span = (data_top.max() - data_top.min()) or 1.0
            step = span * 0.11
            base = data_top.max() + span * 0.10
            panel = panel.assign(
                width=(panel.a.map(positions) - panel.b.map(positions)).abs()
            ).sort_values("width")
            for level, (_, row) in enumerate(panel.iterrows()):
                xa, xb = positions[row.a], positions[row.b]
                y = base + level * step
                ax_top.plot([xa, xa, xb, xb], [y - step * 0.18, y, y, y - step * 0.18],
                            color="black", linewidth=0.7, clip_on=False)
                ax_top.text((xa + xb) / 2, y + step * 0.04, row.stars, ha="center",
                            va="bottom", fontsize=7.5, clip_on=False)
            lo, _ = ax_top.get_ylim()
            ax_top.set_ylim(lo, base + len(panel) * step + span * 0.10)

    # Validity, novelty and uniqueness are all bounded above by 1. The headroom
    # the significance bars need would otherwise draw ticks at 1.05 and above,
    # which would read as values the metric cannot take.
    for ax in fig.axes:
        lo, hi = ax.get_ylim()
        keep = [t for t in ax.get_yticks() if lo <= t <= min(hi, 1.0)]
        if keep:
            ax.set_yticks(keep)
            ax.set_ylim(lo, hi)

    fig.supylabel("Metric value", fontsize=9, x=0.015)

    handles = [Line2D([0], [0], marker="s", linestyle="none", markersize=6,
                      markerfacecolor=COLORS[c], markeredgecolor=COLORS[c],
                      label=f"{PRETTY[c]} (n={counts.get(c, 0)})")
               for c in order]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.13))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for fmt in ("pdf", "png"):
        path = f"{args.out}.{fmt}"
        fig.savefig(path, format=fmt, dpi=600 if fmt == "png" else None)
        print(f"wrote {path}")

    if not stats_frame.empty:
        stats_path = f"{args.out}_stats.csv"
        stats_frame.to_csv(stats_path, index=False)
        print(f"wrote {stats_path}")
        print()
        print(stats_frame[["metric", "a", "b", "diff", "p_holm", "stars"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
