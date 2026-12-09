"""Figures of the report (results/figures/*.png); figures whose data is missing are skipped."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
FIG = R / "figures"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
VARIANTS = ["V1", "V2", "V3", "V4"]
VCOLOR = dict(zip(VARIANTS, SERIES))
VLABEL = {"V1": "V1 static Δ,B,C", "V2": "V2 selective Δ", "V3": "V3 selective B", "V4": "V4 unmodified"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)
    print("wrote", FIG / name)


def recovery_curves():
    runs = {}
    for d in sorted((R / "part1" / "runs").glob("V*_seed*")):
        r = load(d / "result.json")
        if r:
            runs[(r["variant"], r["seed"])] = r
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (v, s), r in sorted(runs.items()):
        x = [c["tokens"] / 1e6 for c in r["curve"]]
        y = [c["val_loss"] for c in r["curve"]]
        ax.plot(x, y, color=VCOLOR[v], linestyle="-" if s == 0 else "--",
                label=f"{VLABEL[v]}" + ("" if s == 0 else f" (seed {s})"))
        if s == 0:
            ax.annotate(v, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT)
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("validation loss (Pile val, nats/token)")
    ax.set_ylim(top=min(6.5, ax.get_ylim()[1]))
    ax.set_title("Part 1: recovery training of the selection variants")
    ax.legend(loc="upper right")
    save(fig, "part1_recovery_curves.png")


def zeroshot_vs_recovered():
    """English perplexity (log scale) and Ukrainian bits per byte: the GPT-NeoX tokenizer splits Ukrainian into many
    more tokens, so Ukrainian is compared in bits per byte only."""
    zs = load(R / "part1" / "zeroshot.json")
    base = load(R / "part1" / "baseline.json")
    if not zs:
        return
    panels = ((("en", "perplexity"), "English (Pile test)", "perplexity (log scale)", True, "{:.1f}", "{:.0f}"),
              (("uk", "bits_per_byte"), "Ukrainian (Kobza)", "bits per byte", False, "{:.2f}", "{:.2f}"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, ((lang, key), title, xlabel, log, fmt_r, fmt_z) in zip(axes, panels):
        for i, v in enumerate(VARIANTS):
            z = zs[v]["eval"][lang][key]
            r = load(R / "part1" / "runs" / f"{v}_seed0" / "result.json")
            ax.scatter([z], [i], color=VCOLOR[v], s=60, marker="o", zorder=3, edgecolor=SURFACE, linewidth=2)
            if r:
                rec = r["eval"][lang][key]
                ax.annotate("", xy=(rec, i), xytext=(z, i), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
                ax.scatter([rec], [i], color=VCOLOR[v], s=60, marker="s", zorder=3, edgecolor=SURFACE, linewidth=2)
                ax.annotate(fmt_r.format(rec), (rec, i), xytext=(0, 8), textcoords="offset points", ha="center",
                            color=TEXT, fontsize=8)
            ax.annotate(fmt_z.format(z), (z, i), xytext=(0, -14), textcoords="offset points", ha="center", color=MUTED,
                        fontsize=8)
        if base:
            ax.axvline(base["eval"][lang][key], color=MUTED, linestyle=":", linewidth=1.2)
        if log:
            ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    axes[0].set_yticks(range(4), [VLABEL[v] for v in VARIANTS])
    axes[0].set_ylim(-0.7, 3.7)
    fig.suptitle("Part 1: zero-shot (circle) and after recovery, seed 0 (square); dotted line = stock model",
                 fontsize=10, color=MUTED)
    save(fig, "part1_zeroshot_vs_recovered.png")


def calibration_ratios():
    cal = load(R / "part1" / "calibration_ratios.json")
    if not cal:
        return
    fig, ax = plt.subplots(figsize=(7, 3.4))
    layers = range(len(cal["B"]))
    ax.plot(layers, cal["B"], color=SERIES[0], marker="o", markersize=4, label="B")
    ax.plot(layers, cal["C"], color=SERIES[1], marker="o", markersize=4, label="C")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("layer")
    ax.set_ylabel("||mean B_k|| / mean ||B_k||")
    ax.set_title("Part 1: how constant B_k and C_k are across tokens (1 = constant)")
    ax.legend(loc="lower left")
    save(fig, "part1_calibration_ratios.png")


def sft_curves():
    curves = {m: load(R / "part2" / m / "curve.json") for m in ("sft_a", "sft_b")}
    if not any(curves.values()):
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    label = {"sft_a": "a: in_proj", "sft_b": "b: in_proj + MLP + attention"}
    for i, (m, c) in enumerate(curves.items()):
        if c:
            ax.plot([p["step"] for p in c], [p["loss"] for p in c], color=SERIES[i], marker="o", markersize=4,
                    label=label[m])
    inst = load(R / "part2" / "eval" / "instruct" / "val.json")
    if inst:
        ax.axhline(inst["loss"], color=MUTED, linestyle=":", linewidth=1.2)
        ax.annotate("official instruct", (ax.get_xlim()[1], inst["loss"]), xytext=(-4, 4), textcoords="offset points",
                    ha="right", color=MUTED, fontsize=8)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation loss (assistant tokens)")
    ax.set_title("Part 2: LoRA SFT of Granite-4.0-H-1B-Base")
    ax.legend(loc="upper right")
    save(fig, "part2_sft_val_loss.png")


if __name__ == "__main__":
    recovery_curves()
    zeroshot_vs_recovered()
    calibration_ratios()
    sft_curves()
