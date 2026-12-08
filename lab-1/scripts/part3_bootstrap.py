import json

import numpy as np

from lcmoe.config import resolve
from lcmoe.gec import WORD, _ngrams

PAIRS = [
    ("mixlora_aux", "lora_param_matched"),
    ("mixlora_aux", "lora_active_matched"),
    ("mixlora_bias", "lora_active_matched"),
    ("mixlora_aux", "mixlora_none"),
    ("mixlora_bias", "mixlora_none"),
    ("lora_param_matched", "lora_r16"),
]


def sentence_stats(rows) -> np.ndarray:
    out = np.zeros((len(rows), 10))
    for i, r in enumerate(rows):
        s, h, ref = WORD.findall(r["source"]), WORD.findall(r["prediction"]), WORD.findall(r["reference"])
        for n in range(1, 5):
            s_ng, h_ng, r_ng = _ngrams(s, n), _ngrams(h, n), _ngrams(ref, n)
            out[i, n - 1] = max(sum((h_ng & r_ng).values()) - sum((h_ng & (s_ng - r_ng)).values()), 0)
            out[i, 4 + n - 1] = max(len(h) + 1 - n, 0)
        out[i, 8], out[i, 9] = len(h), len(ref)
    return out


def corpus_gleu(stats: np.ndarray) -> np.ndarray:
    tot = stats.sum(axis=-2)
    num, den, hyp, ref = tot[..., :4], tot[..., 4:8], tot[..., 8], tot[..., 9]
    log_bp = np.minimum(0.0, 1 - ref / hyp)
    return np.exp(log_bp + np.log(num / den).mean(-1)) * 100


def main() -> None:
    root = resolve("results/part3")
    rng = np.random.default_rng(0)
    stats = {}
    for name in {n for pair in PAIRS for n in pair}:
        rows = [json.loads(line) for line in (root / name / "predictions.jsonl").read_text().splitlines()]
        stats[name] = sentence_stats(rows)
    n = len(next(iter(stats.values())))
    idx = rng.integers(0, n, size=(2000, n))
    result = []
    for a, b in PAIRS:
        diff = corpus_gleu(stats[a][idx]) - corpus_gleu(stats[b][idx])
        point = corpus_gleu(stats[a]) - corpus_gleu(stats[b])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        result.append({"a": a, "b": b, "gleu_diff": float(point), "ci95": [float(lo), float(hi)],
                       "p_a_not_better": float((diff <= 0).mean())})
        print(f"{a:20s} - {b:20s} GLEU {point:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  P(diff <= 0) = {(diff <= 0).mean():.3f}")
    (root / "bootstrap.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
