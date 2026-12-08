import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from lcmoe.config import load_config, resolve
from lcmoe.rope_scaling import RopeSpec, default_inv_freq, dynamic_ntk_inv_freq, ntk_inv_freq, pi_inv_freq, yarn_inv_freq

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
METHOD_LABEL = {"none": "no scaling", "pi": "PI", "ntk": "NTK-aware", "dynamic_ntk": "dynamic NTK", "yarn": "YaRN",
                "pi_ft": "PI + LoRA fine-tune"}
METHOD_COLOR = {"none": SERIES[0], "pi": SERIES[1], "ntk": SERIES[2], "dynamic_ntk": SERIES[3], "yarn": SERIES[4],
                "pi_ft": SERIES[6]}
STRATEGIES = ["no_balance", "aux_1e-3", "aux_1e-2", "aux_1e-2_z", "aux_free", "frozen_router"]
STRATEGY_LABEL = {"base": "base model", "no_balance": "no balancing", "aux_1e-3": "aux loss 1e-3",
                  "aux_1e-2": "aux loss 1e-2", "aux_1e-2_z": "aux 1e-2 + z-loss", "aux_free": "aux-free bias",
                  "frozen_router": "frozen router"}
STRATEGY_COLOR = {"base": MUTED, **{s: SERIES[i] for i, s in enumerate(STRATEGIES)}}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=160)
    plt.close(fig)
    print("wrote", out / name)


def rebin(nll: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    t = nll.shape[1] // size * size
    means = nll[:, :t].astype(np.float64).reshape(nll.shape[0], -1, size).mean(axis=(0, 2))
    centers = np.arange(means.size) * size + size / 2 + 1
    return centers, means


def part1_curves(p1_dir: Path):
    curves = {}
    for method in ("none", "pi", "ntk", "dynamic_ntk", "yarn"):
        f = p1_dir / "training_free" / f"nll_{method}.npy"
        if f.exists():
            curves[method] = np.load(f)
    f = p1_dir / "finetuned_pi" / "nll_pi.npy"
    if f.exists():
        curves["pi_ft"] = np.load(f)
    return curves


def fig_loss_vs_position(curves, train_len, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, zoom in zip(axes, (False, True)):
        for method, nll in curves.items():
            if zoom and method == "none":
                continue
            x, y = rebin(nll, 256)
            ax.plot(x, y, color=METHOD_COLOR[method], label=METHOD_LABEL[method])
        ax.axvline(train_len, color=TEXT, linewidth=1, linestyle="--")
        ax.text(train_len * 1.02, ax.get_ylim()[1], " L_train = 4096", va="top", color=MUTED, fontsize=9)
        ax.set_xlabel("token position (256-token bins)")
        ax.set_ylabel("mean NLL (nats)")
        ax.set_xlim(0, 16384)
        ax.set_title("All methods" if not zoom else "Without plain extrapolation (zoom)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle("Teacher-forced loss vs position, 100 held-out Ukrainian documents", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "p1_loss_vs_position.png", dpi=160)
    plt.close(fig)
    print("wrote", out / "p1_loss_vs_position.png")


def fig_passkey(p1_dir, out):
    rows = []
    for tag, label_suffix in (("training_free", ""), ("finetuned_pi", "_ft")):
        f = p1_dir / tag / "results.json"
        if f.exists():
            for m in json.loads(f.read_text())["methods"]:
                rows.append((m["method"] + label_suffix, m["passkey"]))
    if not rows:
        return
    langs = ["uk", "en"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(rows) + 1.8))
    for ax, lang in zip(axes, langs):
        cells = [[c for c in passkey if c["lang"] == lang] for _, passkey in rows]
        cols = [(c["length"], c["depth"]) for c in cells[0]]
        grid = np.array([[c["accuracy"] for c in row] for row in cells])
        ax.imshow(grid, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if grid[i, j] > 0.6 else TEXT)
        ax.set_xticks(range(len(cols)), [f"{length // 1024}k\n{int(d * 100)}%" for length, d in cols], fontsize=8)
        ax.set_yticks(range(len(rows)), [METHOD_LABEL.get(m, m) for m, _ in rows])
        ax.set_title(f"Passkey retrieval, {'Ukrainian' if lang == 'uk' else 'English'} (length / depth)")
        ax.grid(False)
    save(fig, out, "p1_passkey.png")


def fig_frequency_profile(config, out):
    p1 = config["part1"]
    spec = RopeSpec(500_000.0, 128, p1["train_len"])
    s = p1["scale"]
    base = default_inv_freq(spec.base, spec.dim).double()
    i = np.arange(spec.dim // 2)
    profiles = {
        "pi": pi_inv_freq(spec, s),
        "ntk": ntk_inv_freq(spec, s),
        "yarn": yarn_inv_freq(spec, s)[0],
        "dynamic_ntk": dynamic_ntk_inv_freq(spec, 2 * p1["train_len"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    wl = (2 * np.pi / base).numpy()
    axes[0].semilogy(i, wl, color=METHOD_COLOR["none"], label="wavelength 2π/θ_i")
    axes[0].axhline(p1["train_len"], color=TEXT, linewidth=1, linestyle="--")
    axes[0].text(1, p1["train_len"] * 1.4, "L_train = 4096", color=MUTED, fontsize=9)
    crossing = int(np.argmax(wl > p1["train_len"]))
    axes[0].axvline(crossing, color=MUTED, linewidth=1, linestyle=":")
    axes[0].set_xlabel("rotary pair index i")
    axes[0].set_ylabel("tokens per full rotation")
    axes[0].set_title(f"Pairs i >= {crossing} never complete a rotation in training")
    for method, inv in profiles.items():
        label = METHOD_LABEL[method] + (" (at 8k)" if method == "dynamic_ntk" else "")
        axes[1].plot(i, (inv.double() / base).numpy(), color=METHOD_COLOR[method], label=label)
    axes[1].axvline(crossing, color=MUTED, linewidth=1, linestyle=":")
    axes[1].set_xlabel("rotary pair index i")
    axes[1].set_ylabel("c_i = θ'_i / θ_i")
    axes[1].set_title(f"Frequency profile for s = {s}")
    axes[1].legend(loc="lower left")
    save(fig, out, "p1_frequency_profile.png")


def fig_finetune(p1_dir, out):
    f = p1_dir / "finetune_pi.jsonl"
    if not f.exists():
        return
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    loss = np.array([r["loss"] for r in rows])
    smooth = np.convolve(loss, np.ones(10) / 10, mode="valid")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(np.arange(len(loss)), loss, color=METHOD_COLOR["pi_ft"], alpha=0.25, linewidth=1)
    ax.plot(np.arange(9, len(loss)), smooth, color=METHOD_COLOR["pi_ft"], label="10-step mean")
    ax.set_xlabel("step (one 16,384-token window each)")
    ax.set_ylabel("training NLL (nats)")
    ax.set_title("PI + LoRA fine-tuning at 16k, 16 GB cap")
    ax.legend()
    save(fig, out, "p1_finetune_loss.png")


def part2_results(p2_dir):
    runs = {}
    for f in sorted((p2_dir / "runs").glob("*/result.json")):
        r = json.loads(f.read_text())
        runs[(r["strategy"], r["seed"])] = r
    return runs


def fig_heatmaps(base, runs, out):
    panels = [("base", np.array(base["base"]["routing_test"]["load_fractions"]))]
    panels += [(s, np.array(runs[(s, 0)]["routing_test"]["load_fractions"])) for s in STRATEGIES if (s, 0) in runs]
    n = len(panels)
    cols = min(n, 4)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.5 * rows + 0.6), squeeze=False,
                             layout="constrained")
    norm = LogNorm(vmin=0.05, vmax=8.0)
    for ax, (name, f) in zip(axes.flat, panels):
        rel = np.sort(f * f.shape[1], axis=1)[:, ::-1]
        im = ax.imshow(np.clip(rel, 0.05, 8), cmap=BLUES, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(STRATEGY_LABEL[name], fontsize=10)
        ax.set_xlabel("experts, sorted by load")
        ax.set_ylabel("layer")
        ax.grid(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    cbar.set_label("load / uniform load (log)")
    fig.suptitle("Layer x expert load on the Ukrainian test set (1M tokens)", fontweight="bold")
    fig.savefig(out / "p2_load_heatmaps.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "p2_load_heatmaps.png")


def fig_maxvio_layers(base, runs, out):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    layers = np.arange(len(base["base"]["routing_test"]["max_vio"]))
    ax.plot(layers, base["base"]["routing_test"]["max_vio"], color=STRATEGY_COLOR["base"], linestyle="--",
            label=STRATEGY_LABEL["base"])
    for s in STRATEGIES:
        if (s, 0) in runs:
            ax.plot(layers, runs[(s, 0)]["routing_test"]["max_vio"], color=STRATEGY_COLOR[s], label=STRATEGY_LABEL[s])
    floor = base["noise_floor"]["test_set"]["mean"]
    ax.axhline(floor, color=TEXT, linewidth=1, linestyle=":")
    ax.text(8.5, floor + 0.32, f"random-router noise floor ({floor:.3f})", color=MUTED, fontsize=9)
    ax.axhline(7, color=GRID, linewidth=1)
    ax.text(0, 7.1, "maximum for top-8 of 64 (one expert in every token)", color=MUTED, fontsize=8)
    ax.set_xlabel("layer")
    ax.set_ylabel("global MaxVio")
    ax.set_title("Per-layer global MaxVio on the Ukrainian test set")
    ax.legend(ncol=2, fontsize=8, loc="center right")
    save(fig, out, "p2_maxvio_per_layer.png")


def fig_training_curves(p2_dir, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for s in STRATEGIES:
        f = p2_dir / "runs" / f"{s}_seed0" / "train.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        step = np.array([r["step"] for r in rows])
        mv = np.array([r["batch_max_vio_mean"] for r in rows])
        axes[0].plot(step, mv, color=STRATEGY_COLOR[s], label=STRATEGY_LABEL[s])
        ev = [r for r in rows if "val_nll" in r]
        axes[1].plot([r["step"] for r in ev], [r["val_nll"] for r in ev], color=STRATEGY_COLOR[s], marker="o",
                     markersize=4, label=STRATEGY_LABEL[s])
    axes[0].set_xlabel("optimizer step")
    axes[0].set_ylabel("MaxVio per batch, mean over layers")
    axes[0].set_title("Balance during training (32k-token batches)")
    axes[1].set_xlabel("optimizer step")
    axes[1].set_ylabel("validation NLL (nats)")
    axes[1].set_title("Validation loss (64 sequences)")
    axes[0].legend(fontsize=8)
    save(fig, out, "p2_training_curves.png")


def fig_languages(base, out):
    pl = base["per_language"]
    layers = np.arange(len(pl["js_divergence_uk_en_per_layer"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(layers, pl["js_divergence_uk_en_per_layer"], color=SERIES[0], width=0.7)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("Jensen-Shannon divergence (nats)")
    axes[0].set_title("Ukrainian vs English expert-load distributions (FLORES)")
    for lang, color, label in (("ukr", SERIES[0], "Ukrainian"), ("eng", SERIES[1], "English")):
        axes[1].plot(layers, pl[lang]["routing"]["max_vio"], color=color, label=label)
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("global MaxVio")
    axes[1].set_title("Base-model imbalance per language (FLORES devtest)")
    axes[1].legend()
    save(fig, out, "p2_languages.png")


MIX_VARIANTS = {"mixlora_none": "no balancing", "mixlora_aux": "aux loss 1e-2", "mixlora_bias": "aux-free bias"}


def fig_part3(p3_dir, out):
    found = {v: p3_dir / v for v in MIX_VARIANTS if (p3_dir / v / "result.json").exists()}
    if not found:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (v, d) in enumerate(found.items()):
        r = json.loads((d / "result.json").read_text())
        axes[0].plot(np.arange(len(r["routing_test"]["max_vio"])), r["routing_test"]["max_vio"], color=SERIES[i],
                     label=MIX_VARIANTS[v])
        rows = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
        mv = np.array([row["batch_max_vio_mean"] for row in rows])
        axes[1].plot(np.arange(9, len(mv)), np.convolve(mv, np.ones(10) / 10, mode="valid"), color=SERIES[i],
                     label=MIX_VARIANTS[v])
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("global MaxVio on the test set")
    axes[0].set_title("MixLoRA expert balance per layer")
    axes[1].set_xlabel("optimizer step")
    axes[1].set_ylabel("MaxVio per batch, mean over layers (10-step mean)")
    axes[1].set_title("Balance during SFT")
    axes[0].legend()
    save(fig, out, "p3_mixlora_balance.png")

    fig, axes = plt.subplots(1, len(found), figsize=(3.2 * len(found), 4.6), squeeze=False, layout="constrained")
    norm = LogNorm(vmin=0.05, vmax=4.0)
    for ax, (v, d) in zip(axes[0], found.items()):
        f = np.array(json.loads((d / "result.json").read_text())["routing_test"]["load_fractions"])
        im = ax.imshow(np.clip(f * f.shape[1], 0.05, 4.0), cmap=BLUES, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(MIX_VARIANTS[v], fontsize=10)
        ax.set_xlabel("expert")
        ax.set_ylabel("layer")
        ax.grid(False)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    cbar.set_label("load / uniform load (log)")
    fig.suptitle("MixLoRA layer x expert load, Spivavtor GEC test set", fontweight="bold")
    fig.savefig(out / "p3_mixlora_heatmaps.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / "p3_mixlora_heatmaps.png")


def main() -> None:
    config = load_config()
    out = resolve("results/figures")
    out.mkdir(parents=True, exist_ok=True)
    p1_dir, p2_dir = resolve("results/part1"), resolve("results/part2")
    fig_frequency_profile(config, out)
    curves = part1_curves(p1_dir)
    if curves:
        fig_loss_vs_position(curves, config["part1"]["train_len"], out)
    fig_passkey(p1_dir, out)
    fig_finetune(p1_dir, out)
    base_file = p2_dir / "base_analysis.json"
    if base_file.exists():
        base = json.loads(base_file.read_text())
        runs = part2_results(p2_dir)
        fig_languages(base, out)
        fig_heatmaps(base, runs, out)
        fig_maxvio_layers(base, runs, out)
        fig_training_curves(p2_dir, out)
    fig_part3(resolve("results/part3"), out)


if __name__ == "__main__":
    main()
