"""Four readouts of a decision on one backbone (Qwen3-0.6B). h is the final-norm hidden state.

R0  option letters, zero-shot (family c): the chat prompt lists the options as A, B, C, ...; scores are the logits
    of the K letter tokens at the answer position (the token after the empty thinking block). A Noul lists its two
    options without letters and is read from the logits of the "yes" and "no" tokens.
R1  packed option markers (family b): state, then the option block <|box_start|> o_1 <|box_end|> ... <|box_start|>
    o_K <|box_end|>; the whole block attends in both directions (the state stays causal);
    z_k = w^T h(<|box_start|> before option k).
R2  pointer head (family d): the same sequence followed by the decision token <|fim_suffix|>, ordinary causal mask;
    z_k = (W_q h_q + b_q)^T (W_k h_k + b_k) / sqrt(256), h_q at the decision token, h_k at <|box_end|> of option k.
R3  one yes/no question per option, packed (family c): state, then K questions "Is the answer {o_k}? Answer:" that
    each see the state and themselves only (block mask), with position ids restarting at the end of the state;
    p_k = sigmoid(z_yes - z_no) at the last token of question k; pi_k = p_k / sum_j p_j. A Noul is one question
    about its statement, read as p without renormalisation.

Every readout returns option scores `z` [B, K_max] (padded with -inf) such that softmax(z / T) is the decision
(for R3, z_k = log sigmoid(s_k / T) is returned for a given T, so the same softmax renormalises).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

READOUTS = ("R0", "R1", "R2", "R3")
LETTERS = "ABCDEFGH"


@dataclass
class Tok:
    """Token ids used by the readouts (checked in the tests)."""

    box_start: int
    box_end: int
    decision: int
    letters: list[int]
    yes: int  # R0: "yes" right after the thinking block (no leading space)
    no: int
    q_yes: int  # R3: " yes" after "Answer:"
    q_no: int

    @classmethod
    def of(cls, tok):
        if isinstance(getattr(tok, "ids", None), cls):  # a stand-in tokenizer in the tests
            return tok.ids
        one = lambda s: _single(tok, s)
        return cls(one("<|box_start|>"), one("<|box_end|>"), one("<|fim_suffix|>"), [one(c) for c in LETTERS],
                   one("yes"), one("no"), one(" yes"), one(" no"))


def _single(tok, s: str) -> int:
    ids = tok.encode(s, add_special_tokens=False)
    assert len(ids) == 1, (s, ids)
    return ids[0]


def state_text(rec: dict) -> str:
    return f"<|im_start|>user\n{rec['context']}\n\nQuestion: {rec['question']}\nOptions:"


def r0_prompt(tok, rec: dict) -> list[int]:
    if rec["qtype"] == "noul":
        body = (f"{rec['context']}\n\nStatement: {rec['question']}\nOptions:\n" + "\n".join(rec["options"])
                + "\n\nIs the statement true? Answer with yes or no only.")
    else:
        body = (f"{rec['context']}\n\nQuestion: {rec['question']}\nOptions:\n"
                + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(rec["options"]))
                + "\n\nAnswer with the letter of the correct option only.")
    return tok.apply_chat_template([{"role": "user", "content": body}], add_generation_prompt=True, tokenize=True,
                                   enable_thinking=False)


@dataclass
class Seq:
    """One packed sequence: token ids, position ids, an allowed-attention matrix and the read positions."""

    ids: list[int]
    pos: list[int]
    allow: torch.Tensor  # bool [T, T]
    read: list[int]  # R0: [answer position]; R1: markers; R2: closing markers; R3: last token of each question
    query: int = -1  # R2: decision token position
    n_options: int = 0


def causal(T: int) -> torch.Tensor:
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def build(readout: str, tok, ids: Tok, rec: dict) -> Seq:
    K = len(rec["options"])
    if readout == "R0":
        p = r0_prompt(tok, rec)
        return Seq(p, list(range(len(p))), causal(len(p)), [len(p) - 1], n_options=K)
    state = tok.encode(state_text(rec), add_special_tokens=False)
    S = len(state)
    if readout in ("R1", "R2"):
        seq, read = list(state), []
        for o in rec["options"]:
            read.append(len(seq) if readout == "R1" else None)
            seq += [ids.box_start] + tok.encode(" " + o, add_special_tokens=False) + [ids.box_end]
            if readout == "R2":
                read[-1] = len(seq) - 1
        q = -1
        if readout == "R2":
            seq.append(ids.decision)
            q = len(seq) - 1
        T = len(seq)
        allow = causal(T)
        if readout == "R1":
            allow[S:, S:] = True  # the option block attends in both directions
        return Seq(seq, list(range(T)), allow, read, q, K)
    if readout == "R3":
        qs = ([f" Is the statement true? {rec['statement']} Answer:"] if rec["qtype"] == "noul"
              else [f" Is the answer {o}? Answer:" for o in rec["options"]])
        seq, pos, read, spans = list(state), list(range(S)), [], []
        for qtext in qs:
            qi = tok.encode(qtext, add_special_tokens=False)
            a = len(seq)
            seq += qi
            pos += list(range(S, S + len(qi)))  # positions restart at the end of the state
            spans.append((a, len(seq)))
            read.append(len(seq) - 1)
        T = len(seq)
        allow = torch.zeros(T, T, dtype=torch.bool)
        allow[:S, :S] = causal(S)
        for a, b in spans:
            allow[a:b, :S] = True
            allow[a:b, a:b] = causal(b - a)
        return Seq(seq, pos, allow, read, n_options=len(qs))
    raise ValueError(readout)


@dataclass
class Batch:
    ids: torch.Tensor  # [B, T]
    pos: torch.Tensor  # [B, T]
    mask: torch.Tensor  # additive float [B, 1, T, T]
    read: torch.Tensor  # [B, K_max] (0 where padded)
    read_valid: torch.Tensor  # bool [B, K_max]
    query: torch.Tensor  # [B]
    gold: torch.Tensor  # [B]
    n_opts: torch.Tensor  # [B] number of options of the decision
    lengths: list[int]


def collate(seqs: list[Seq], golds: list[int], pad_id: int, dtype=torch.float32, device="cpu") -> Batch:
    B, T = len(seqs), max(len(s.ids) for s in seqs)
    kmax = max(len(s.read) for s in seqs)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    pos = torch.zeros((B, T), dtype=torch.long)
    allow = torch.zeros((B, T, T), dtype=torch.bool)
    read = torch.zeros((B, kmax), dtype=torch.long)
    rv = torch.zeros((B, kmax), dtype=torch.bool)
    for b, s in enumerate(seqs):
        n = len(s.ids)
        ids[b, :n] = torch.tensor(s.ids)
        pos[b, :n] = torch.tensor(s.pos)
        allow[b, :n, :n] = s.allow
        allow[b, n:, n:] = torch.eye(T - n, dtype=torch.bool)  # padding attends to itself only (no NaN rows)
        read[b, : len(s.read)] = torch.tensor(s.read)
        rv[b, : len(s.read)] = True
    mask = torch.zeros((B, 1, T, T), dtype=dtype)
    mask.masked_fill_(~allow[:, None], torch.finfo(dtype).min)
    return Batch(ids.to(device), pos.to(device), mask.to(device), read.to(device), rv.to(device),
                 torch.tensor([s.query for s in seqs], device=device), torch.tensor(golds, device=device),
                 torch.tensor([s.n_options for s in seqs], device=device), [len(s.ids) for s in seqs])


class Heads(nn.Module):
    """Trainable heads (fp32): R1 w, R2 W_q / W_k. Initialised randomly, not at zero."""

    def __init__(self, hidden: int, d_ptr: int = 256, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(torch.randn(hidden, generator=g) / math.sqrt(hidden))
        self.wq = nn.Linear(hidden, d_ptr)
        self.wk = nn.Linear(hidden, d_ptr)
        for lin in (self.wq, self.wk):
            # small enough that the initial pointer logits are O(1) (final-norm states have large norms)
            nn.init.normal_(lin.weight, std=0.25 / math.sqrt(hidden), generator=g)
            nn.init.normal_(lin.bias, std=0.02, generator=g)
        self.d_ptr = d_ptr


def hidden(backbone, batch: Batch) -> torch.Tensor:
    """Final-norm hidden states [B, T, H] under the batch's explicit 4D mask and position ids."""
    out = backbone(input_ids=batch.ids, position_ids=batch.pos, attention_mask=batch.mask, use_cache=False)
    return out.last_hidden_state


def gather_h(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.gather(h, 1, idx[..., None].expand(-1, -1, h.shape[-1]))


def scores(readout: str, backbone, lm_head_w: torch.Tensor, heads: Heads | None, batch: Batch, ids: Tok,
           qtypes: list[str]) -> torch.Tensor:
    """Raw option scores [B, K_max]: logits for R0-R2 (softmax gives the decision); for R3 the yes-no logit
    difference s_k (the decision is s -> sigmoid -> renormalise, see `probs`). Padded options are -inf.
    Also returns, for R0, the probability mass of the whole vocabulary that falls on the K option tokens."""
    h = hidden(backbone, batch)
    hk = gather_h(h, batch.read).float()  # [B, K, H]
    neg = torch.tensor(-torch.inf, device=hk.device)
    if readout == "R0":
        logits = hk[:, 0] @ lm_head_w.float().T  # [B, V]  (only the answer position)
        letters = torch.tensor(ids.letters, device=hk.device)
        z = torch.full((h.shape[0], 8), -torch.inf, device=hk.device)
        for b, qt in enumerate(qtypes):
            if qt == "noul":
                z[b, :2] = logits[b, [ids.yes, ids.no]]
            else:
                z[b] = logits[b, letters]
        valid = torch.arange(8, device=z.device)[None] < batch.n_opts[:, None]
        z = torch.where(valid, z, neg)
        mass = torch.logsumexp(torch.where(valid, z - torch.logsumexp(logits, -1, keepdim=True), neg), -1).exp()
        return z, mass
    if readout == "R1":
        z = hk @ heads.w
    elif readout == "R2":
        hq = gather_h(h, batch.query[:, None]).float()[:, 0]
        q = heads.wq(hq)
        k = heads.wk(hk)
        z = (k @ q[..., None]).squeeze(-1) / math.sqrt(heads.d_ptr)
    elif readout == "R3":
        w = lm_head_w[[ids.q_yes, ids.q_no]].float()
        yn = hk @ w.T  # [B, K, 2]
        z = yn[..., 0] - yn[..., 1]
    else:
        raise ValueError(readout)
    return torch.where(batch.read_valid, z, neg), None


def probs(readout: str, z: torch.Tensor, valid: torch.Tensor, qtypes: list[str], T: float = 1.0) -> torch.Tensor:
    """Decision probabilities [B, K_max] at temperature T. R3 Noul: [p, 1 - p] (yes, no) without renormalisation."""
    if readout != "R3":
        zz = torch.where(valid, z / T, torch.tensor(-torch.inf, device=z.device))
        return torch.softmax(zz, dim=-1)
    p = torch.sigmoid(z / T) * valid
    out = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
    for b, qt in enumerate(qtypes):
        if qt == "noul":
            out[b] = 0
            out[b, 0], out[b, 1] = p[b, 0], 1 - p[b, 0]
    return out


def loss(readout: str, z: torch.Tensor, batch: Batch, qtypes: list[str]) -> torch.Tensor:
    """Cross-entropy over the options (R1, R2); binary cross-entropy per option with the gold label (R3)."""
    if readout in ("R1", "R2"):
        return F.cross_entropy(z, batch.gold)
    tgt = torch.zeros_like(z)
    for b, qt in enumerate(qtypes):
        if qt == "noul":
            tgt[b, 0] = 1.0 if int(batch.gold[b]) == 0 else 0.0  # one question: is the statement true
        else:
            tgt[b, int(batch.gold[b])] = 1.0
    zz = torch.where(batch.read_valid, z, torch.zeros_like(z))
    l = F.binary_cross_entropy_with_logits(zz, tgt, reduction="none")
    return (l * batch.read_valid).sum() / batch.read_valid.sum()
