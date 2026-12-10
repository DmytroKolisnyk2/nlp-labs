"""Part 2, task 5 and the success criteria: temperatures, accuracies, calibration, flip rate, prefill cost.

Reads results/part2/runs/*/scores_*.npz (raw scores), writes results/part2/summary.json, results/part2/table.md and
results/figures/p2_reliability_*.png. CPU only.

Temperatures: one per readout and question type, minimising the negative log-likelihood on the BANKING77
validation items (Choice) and on the Typed Decisions validation Nouls (Noul); R0-R2 divide the option logits by T,
R3 divides z_yes - z_no by T before renormalising.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from dlmdec import p2_data
from dlmdec.common import ROOT, load_config, read_json, write_json

RUNS = ROOT / "results" / "part2" / "runs"
FIG = ROOT / "results" / "figures"


def probs(readout: str, z: np.ndarray, qtype: np.ndarray, T: float) -> np.ndarray:
    valid = np.isfinite(z)
    if readout != "R3":
        zz = np.where(valid, z / T, -np.inf)
        zz = zz - zz.max(1, keepdims=True)
        e = np.where(valid, np.exp(zz), 0)
        return e / e.sum(1, keepdims=True)
    s = np.where(valid, 1 / (1 + np.exp(-np.where(valid, z, 0) / T)), 0)
    out = s / np.clip(s.sum(1, keepdims=True), 1e-30, None)
    noul = qtype == "noul"
    out[noul] = 0
    out[noul, 0], out[noul, 1] = s[noul, 0], 1 - s[noul, 0]
    return out


def predict(readout: str, z: np.ndarray, qtype: np.ndarray) -> np.ndarray:
    """Index of the chosen option. Not z.argmax for an R3 Noul: its one score is z_yes - z_no, and the decision is
    yes (index 0) when it is positive, no (index 1) otherwise."""
    return probs(readout, z, qtype, 1.0).argmax(1)


def nll(readout, z, gold, qtype, T):
    p = probs(readout, z, qtype, T)
    return float(-np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, None)).mean())


def fit_T(readout, z, gold, qtype) -> float:
    r = minimize_scalar(lambda lt: nll(readout, z, gold, qtype, np.exp(lt)), bounds=(np.log(0.02), np.log(50)),
                        method="bounded")
    return float(np.exp(r.x))


def ece(p: np.ndarray, gold: np.ndarray, bins: int) -> dict:
    conf, pred = p.max(1), p.argmax(1)
    corr = (pred == gold).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
            rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "acc": float(corr[m].mean()), "conf": float(conf[m].mean())})
    return {"ece": float(e), "mean_conf": float(conf.mean()), "acc": float(corr.mean()), "bins": rows}


def load_run(name):
    d = RUNS / name
    return {s: dict(np.load(d / f"scores_{s}.npz")) for s in
            ["val_banking", "val_td", "test_banking", "test_banking_rev", "test_td", "test_ua"]}, read_json(d / "meta.json")


def analyze(name, bins, seen_mask):
    readout = name.split("_")[0]
    S, meta = load_run(name)
    vb, vt = S["val_banking"], S["val_td"]
    nm = vt["qtype"] == "noul"
    T = {"choice": fit_T(readout, vb["z"], vb["gold"], vb["qtype"]),
         "noul": fit_T(readout, vt["z"][nm], vt["gold"][nm], vt["qtype"][nm])}
    tb = S["test_banking"]
    res = {"readout": readout, "run": name, "temperature": T}

    def acc(s, m=None):
        m = np.ones(len(s["gold"]), bool) if m is None else m
        return float((predict(readout, s["z"][m], s["qtype"][m]) == s["gold"][m]).mean())

    res["acc_seen"], res["acc_held_out"] = acc(tb, seen_mask), acc(tb, ~seen_mask)
    td = S["test_td"]
    res["td_choice"] = acc(td, td["qtype"] == "choice")
    res["td_noul"] = acc(td, td["qtype"] == "noul")
    ua = S["test_ua"]
    res["ua_acc"] = acc(ua)
    res["ua_majority_share"] = float(np.bincount(ua["gold"]).max() / len(ua["gold"]))
    for key, s, m in (("seen", tb, seen_mask), ("held_out", tb, ~seen_mask), ("ua", ua, None)):
        m = np.ones(len(s["gold"]), bool) if m is None else m
        p0 = probs(readout, s["z"][m], s["qtype"][m], 1.0)
        p1 = probs(readout, s["z"][m], s["qtype"][m], T["choice"])
        res[f"ece_{key}_before"] = ece(p0, s["gold"][m], bins)
        res[f"ece_{key}_after"] = ece(p1, s["gold"][m], bins)
    rv = S["test_banking_rev"]
    K = tb["n_opts"]
    pred, pred_rev = predict(readout, tb["z"], tb["qtype"]), predict(readout, rv["z"], rv["qtype"])
    flips = pred_rev != (K - 1 - pred)  # compared by option text: index k in the original is K-1-k reversed
    res["flip_rate"] = float(flips.mean())
    res["flip_rate_seen"], res["flip_rate_held_out"] = float(flips[seen_mask].mean()), float(flips[~seen_mask].mean())
    res["acc_reversed"] = acc(rv)
    res["prefill_tokens"] = float(tb["prefill"].mean())
    res["prefill_tokens_td"] = float(td["prefill"].mean())
    res["trainable"] = meta.get("trainable", {"total": 0})
    res["train_seconds"] = meta.get("train_seconds")
    res["gpu"] = meta["gpu"]["device"] if isinstance(meta.get("gpu"), dict) else None
    if readout == "R3":  # sum of the raw yes-probabilities over the options, before renormalisation
        for key, d in (("banking", tb), ("ua", ua)):
            v = np.isfinite(d["z"])
            pk = np.where(v, 1 / (1 + np.exp(-np.where(v, d["z"], 0))), 0)
            res[f"r3_sum_p_{key}"] = float(pk.sum(1).mean())
            res[f"r3_max_p_{key}"] = float(pk.max(1).mean())
    if "option_mass" in tb:
        res["r0_option_mass_banking"] = float(tb["option_mass"].mean())
        res["r0_option_mass_td_noul"] = float(td["option_mass"][td["qtype"] == "noul"].mean())
        res["r0_option_mass_ua"] = float(ua["option_mass"].mean())
    return res


def reliability(res: dict, path: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, key, title in zip(axes, ("seen", "held_out", "ua"), ("seen intents", "held-out intents", "UAReviews")):
        for when, color in (("before", "#888888"), ("after", "#1f6feb")):
            b = res[f"ece_{key}_{when}"]
            ax.plot([r["conf"] for r in b["bins"]], [r["acc"] for r in b["bins"]], "o-", color=color,
                    label=f"{when} T (ECE {100 * b['ece']:.1f})")
        ax.plot([0, 1], [0, 1], ":", color="black", lw=1)
        ax.set_title(f"{res['run']}: {title}")
        ax.set_xlabel("confidence (15 equal-width bins)")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def paired(out: dict, seen: np.ndarray, cfg: dict) -> dict:
    """Paired comparisons of held-out accuracy between the seed-0 runs (same 680 queries): McNemar and bootstrap."""
    from dlmdec.stats import mcnemar, paired_bootstrap

    corr = {}
    for k in out:
        S, _ = load_run(k)
        tb = S["test_banking"]
        corr[k] = (predict(k.split("_")[0], tb["z"], tb["qtype"]) == tb["gold"])[~seen]
    runs = [k for k in corr if k.endswith(f"_s{cfg['seed']}")]
    res = {}
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            res[f"{a} vs {b}"] = {**mcnemar(corr[a], corr[b]), **paired_bootstrap(corr[a], corr[b], 10000)}
    return res


def write_table(out: dict, path: Path):
    p = lambda x: f"{100 * x:.1f}"
    r0 = next((v for k, v in out.items() if k.startswith("R0")), None)
    pairs = out.get("paired_held_out", {})
    r0_drop = r0["acc_seen"] - r0["acc_held_out"] if r0 else float("nan")
    L = ["| run | seen | held-out | drop (R0 drop) | TD Choice | TD Noul | UAReviews (majority) | ECE seen before/after | "
         "ECE held-out before/after | ECE UA before/after | flip rate | prefill tokens BANKING77 / TD | trainable | "
         "T choice / Noul |", "|---" * 14 + "|"]
    for k, v in out.items():
        if k == "paired_held_out":
            continue
        drop = v["acc_seen"] - v["acc_held_out"]
        tr = v["trainable"]["total"]
        L.append(f"| {k} | {p(v['acc_seen'])} | {p(v['acc_held_out'])} | {p(drop)} ({p(r0_drop)}) | {p(v['td_choice'])} | "
                 f"{p(v['td_noul'])} | {p(v['ua_acc'])} ({p(v['ua_majority_share'])}) | "
                 f"{p(v['ece_seen_before']['ece'])} / {p(v['ece_seen_after']['ece'])} | "
                 f"{p(v['ece_held_out_before']['ece'])} / {p(v['ece_held_out_after']['ece'])} | "
                 f"{p(v['ece_ua_before']['ece'])} / {p(v['ece_ua_after']['ece'])} | {p(v['flip_rate'])} | "
                 f"{v['prefill_tokens']:.1f} / {v['prefill_tokens_td']:.1f} | {tr:,} | "
                 f"{v['temperature']['choice']:.2f} / {v['temperature']['noul']:.2f} |")
    L += ["", "Held-out accuracy, paired over the same 680 queries (difference = second - first):", "",
          "| pair | diff [95% bootstrap CI] | first only / second only | McNemar p |", "|---|---|---|---|"]
    for k, v in pairs.items():
        L.append(f"| {k} | {p(v['diff'])} [{p(v['lo'])}, {p(v['hi'])}] | {v['a_only']} / {v['b_only']} | {v['p']:.3f} |")
    path.write_text("\n".join(L) + "\n")


def main():
    cfg = load_config()["part2"]
    seen = np.array([r["intent_seen"] for r in p2_data.load("test_banking")])
    out = {}
    for d in sorted(RUNS.iterdir()):
        if (d / "meta.json").exists():
            out[d.name] = analyze(d.name, cfg["ece_bins"], seen)
            r = out[d.name]
            print(f"{d.name}: seen {r['acc_seen']:.3f} held-out {r['acc_held_out']:.3f} TD {r['td_choice']:.3f}/"
                  f"{r['td_noul']:.3f} UA {r['ua_acc']:.3f} flip {r['flip_rate']:.3f} T {r['temperature']}")
    out["paired_held_out"] = paired(out, seen, cfg)
    write_json(ROOT / "results" / "part2" / "summary.json", out)
    write_table(out, ROOT / "results" / "part2" / "table.md")
    main_runs = [k for k in out if k.endswith(f"_s{cfg['seed']}")]
    trained = [k for k in main_runs if not k.startswith("R0")]
    if trained:
        best = max(trained, key=lambda k: out[k]["acc_held_out"])
        reliability(out[best], FIG / f"p2_reliability_{best}.png")
        print("reliability diagram for", best)


if __name__ == "__main__":
    main()
