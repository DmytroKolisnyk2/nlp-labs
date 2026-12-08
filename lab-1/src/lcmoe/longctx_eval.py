from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from lcmoe.modeling import efficient_attention, lm_nll


@torch.no_grad()
def per_token_nll(model, docs: list[np.ndarray], seq_len: int, bos_id: int) -> np.ndarray:
    device = next(model.parameters()).device
    out = np.zeros((len(docs), seq_len - 1), dtype=np.float32)
    for row, doc in enumerate(docs):
        ids = torch.tensor([bos_id, *doc[: seq_len - 1]], device=device)[None]
        with efficient_attention():
            out[row] = lm_nll(model, ids)[0].float().cpu().numpy()
    return out


def bin_positions(nll: np.ndarray, bin_size: int) -> tuple[np.ndarray, np.ndarray]:
    positions = np.arange(1, nll.shape[1] + 1)
    bins = (positions - 1) // bin_size
    n_bins = bins.max() + 1
    means = np.array([nll[:, bins == b].mean() for b in range(n_bins)])
    ends = np.array([(b + 1) * bin_size for b in range(n_bins)])
    return ends, means


PASSKEY = {
    "en": {
        "intro": "There is an important info hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about the important information there.\n",
        "filler": "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ",
        "needle": "The pass key is {key}. Remember it. {key} is the pass key. ",
        "question": "What is the pass key? The pass key is",
    },
    "uk": {
        "intro": "У великому обсязі нерелевантного тексту захована важлива інформація. "
        "Знайди її та запам'ятай. Потім я спитаю тебе про неї.\n",
        "filler": "Трава зелена. Небо синє. Сонце жовте. Ось ми й тут. Туди й назад. ",
        "needle": "Ключ доступу — {key}. Запам'ятай його. {key} — це ключ доступу. ",
        "question": "Який ключ доступу? Ключ доступу —",
    },
}


def build_passkey(tokenizer, lang: str, total_len: int, depth: float, key: str) -> tuple[list[int], list[int]]:
    parts = PASSKEY[lang]
    filler_tokens = len(tokenizer(parts["filler"] * 20, add_special_tokens=False).input_ids) / 20
    fixed = parts["intro"] + parts["needle"].format(key=key) + parts["question"] + " " + key
    budget = total_len - len(tokenizer(fixed).input_ids) - 8
    n_filler = max(int(budget / filler_tokens), 1)
    n_before = round(n_filler * depth)
    prompt = (
        parts["intro"]
        + parts["filler"] * n_before
        + parts["needle"].format(key=key)
        + parts["filler"] * (n_filler - n_before)
        + parts["question"]
    )
    prompt_ids = tokenizer(prompt).input_ids
    full_ids = tokenizer(prompt + " " + key).input_ids
    assert full_ids[: len(prompt_ids)] == prompt_ids, "answer tokenization must extend the prompt"
    return prompt_ids, full_ids[len(prompt_ids) :]


@torch.no_grad()
def score_passkey(model, prompt_ids: list[int], answer_ids: list[int]) -> tuple[bool, float]:
    device = next(model.parameters()).device
    ids = torch.tensor(prompt_ids + answer_ids, device=device)[None]
    with efficient_attention():
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    n = len(answer_ids)
    logits = F.linear(hidden[-n - 1 : -1], model.lm_head.weight).float()
    target = torch.tensor(answer_ids, device=device)
    logprob = torch.log_softmax(logits, -1).gather(1, target[:, None]).sum().item()
    return bool((logits.argmax(-1) == target).all().item()), logprob


@torch.no_grad()
def generate_passkey(model, tokenizer, prompt_ids: list[int], max_new_tokens: int = 8) -> str:
    device = next(model.parameters()).device
    ids = torch.tensor(prompt_ids, device=device)[None]
    with efficient_attention():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, len(prompt_ids) :], skip_special_tokens=True)


def passkey_keys(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [str(rng.randint(10_000, 99_999)) for _ in range(n)]
