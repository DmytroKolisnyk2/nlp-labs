"""Batched decoding: the block-diffusion sampler of Fast-dLLM v2 with four unmasking rules, and greedy
autoregressive decoding for the parent. Both run on `fwd.forward` and record the same statistics.

Block diffusion (the reference is `Fast_dLLM_QwenForCausalLM.generate` with use_block_cache=False, temperature=0):
  * the prompt's complete 32-token blocks are prefilled into the cache under a block-causal mask; if the prompt
    ends on a block boundary, the first answer token is read from the last prefill logit (greedy);
  * the current block is the next 32 positions (the rest of the prompt's last block, if any, then masks);
  * each pass feeds the whole current block after the row's cache; the logit for position i is read at position
    i - 1 (the model keeps the autoregressive shift); the masked positions of the current 8-token sub-block are
    unmasked by the rule; sub-blocks are filled left to right;
  * a block without masks is fed once more, its keys/values enter the cache, and the next block's first token is
    the greedy prediction at its last position;
  * a row stops when its block holds <|im_end|> with no mask before it, after `num_blocks` blocks (reference
    semantics), or once `max_answer_tokens` answer tokens are decoded.
The reference stops the whole batch on the first row's stop token (`nonzero()[0]`); here every row stops on its
own and leaves the batch.

Rules for the masked positions M of the current sub-block (top-1 probability p_i, top-2 probability q_i):
  threshold(tau): commit {i in M : p_i > tau} and always argmax_i p_i     (reference rule; tau = 1 -> 1 token)
  low_confidence(k): commit the k positions with the largest p_i
  margin(k):         commit the k positions with the largest p_i - q_i
  random(k):         commit k positions uniformly at random (one seeded generator per problem)
Every committed position takes its greedy token.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .fwd import RowCache, forward

BLOCK, SUB = 32, 8


@dataclass
class Rule:
    kind: str  # threshold | low_confidence | margin | random
    tau: float = 1.0
    k: int = 1

    @property
    def name(self) -> str:
        return f"threshold_{self.tau:g}" if self.kind == "threshold" else f"{self.kind}_k{self.k}"


@dataclass
class RowResult:
    tokens: list[int]  # answer tokens, up to (not including) the stop token, cut at max_answer_tokens
    stopped: bool  # ended with the stop token
    passes: int  # forward passes in which this row was unfinished, the prefill included
    commit_gaps: list = field(default_factory=list)  # diagnostics (see `record_commits`)


@dataclass
class BatchStats:
    calls: int = 0  # batched forward calls (the prefill included)
    seconds: float = 0.0  # wall time of the whole batch (cuda-synchronised)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _greedy(p: torch.Tensor, mask_id: int | None) -> torch.Tensor:
    """argmax token; if it is the mask token itself, the runner-up (committing a mask would never terminate; the
    reference has no such guard and would loop, so where it terminates the two agree)."""
    x = p.argmax(dim=-1)
    if mask_id is not None and bool((x == mask_id).any()):
        x = torch.where(x == mask_id, torch.topk(p, 2, dim=-1).indices[..., 1], x)
    return x


def _choose(rule: Rule, logits: torch.Tensor, masked: torch.Tensor, gens: list, rows: list[int],
            mask_id: int | None = None):
    """logits [B, 8, V] of the current sub-block, masked [B, 8] -> (tokens [B, 8], commit [B, 8], p1 [B, 8])."""
    p = torch.softmax(logits, dim=-1)  # same dtype path as the reference (fp16 in, fp16 out)
    x1 = _greedy(p, mask_id)
    p1 = torch.gather(p, -1, x1[..., None]).squeeze(-1)
    p1m = torch.where(masked, p1, -torch.inf)
    n_masked = masked.sum(-1)
    if rule.kind == "threshold":
        commit = p1m > rule.tau
        commit[torch.arange(p1m.shape[0]), p1m.argmax(-1)] = True
        commit &= masked
        return x1, commit, p1
    if rule.kind == "low_confidence":
        score = p1m
    elif rule.kind == "margin":
        top2 = torch.topk(p, 2, dim=-1).values
        score = torch.where(masked, top2[..., 0] - top2[..., 1], -torch.inf)
    elif rule.kind == "random":
        score = torch.full_like(p1, -torch.inf, dtype=torch.float32)
        for b, r in enumerate(rows):
            m_idx = masked[b].nonzero().flatten().cpu()
            perm = m_idx[torch.randperm(len(m_idx), generator=gens[r])]
            score[b, perm.to(score.device)] = torch.arange(len(perm), 0, -1, device=score.device, dtype=score.dtype)
    else:
        raise ValueError(rule.kind)
    kk = torch.clamp(n_masked, max=rule.k)
    order = torch.argsort(score.float(), dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(order.shape[1], device=order.device)[None].expand_as(order))
    commit = (rank < kk[:, None]) & masked
    return x1, commit, p1


@torch.no_grad()
def diffusion_generate(
    model,
    prompts: list[list[int]],
    rule: Rule,
    mask_id: int,
    stop_id: int,
    num_blocks: int | None = None,
    max_answer_tokens: int | None = None,
    seeds: list[int] | None = None,
    record_commits: bool = False,
) -> tuple[list[RowResult], BatchStats]:
    dev = next(model.parameters()).device
    B = len(prompts)
    L = [len(p) for p in prompts]
    assert min(L) > BLOCK, "prompts must be longer than one block (the reference skips the prefill otherwise)"
    assert num_blocks is not None or max_answer_tokens is not None
    gens = [torch.Generator().manual_seed(s) for s in (seeds or [0] * B)]
    stats = BatchStats()
    _sync(dev)
    t_start = time.perf_counter()

    # ---- prefill of the complete prompt blocks (block-causal), right-padded ----
    C = [l // BLOCK * BLOCK for l in L]
    c_max = max(C)
    n_ans_cap = (num_blocks or 0) * BLOCK + (max_answer_tokens or 0) + 2 * BLOCK
    t_max = max(L) + n_ans_cap + BLOCK
    cache = RowCache.empty(model, B, t_max)
    ids = torch.full((B, c_max), stop_id, dtype=torch.long)
    for b, p in enumerate(prompts):
        ids[b, : C[b]] = torch.tensor(p[: C[b]])
    ids = ids.to(dev)
    pos = torch.arange(c_max, device=dev)[None].expand(B, -1)
    qb = torch.arange(c_max, device=dev) // BLOCK
    bmask = qb[:, None] >= qb[None, :]  # block-causal
    valid = torch.arange(c_max, device=dev)[None] < torch.tensor(C, device=dev)[:, None]
    bmask = (bmask[None] & valid[:, None, :]) | torch.eye(c_max, dtype=torch.bool, device=dev)[None]
    adv = torch.tensor(C, device=dev)
    # logits of every prefill position, as the reference computes them (same lm_head GEMM shape at batch 1)
    logits = forward(model, ids, pos, cache, bmask, adv, logits_for="all")
    stats.calls += 1
    first_tok = _greedy(logits[torch.arange(B, device=dev), adv - 1], mask_id).tolist()
    del logits

    # ---- per-row state ----
    blk = torch.full((B, BLOCK), mask_id, dtype=torch.long)
    gen = torch.ones((B, BLOCK), dtype=torch.bool)  # positions that were masks at block start
    answer: list[list[int]] = [[] for _ in range(B)]  # answer tokens of completed blocks (+ AR tokens)
    blocks_done = [0] * B
    passes = [1] * B
    finished = [False] * B
    stopped = [False] * B
    gaps: list[list] = [[] for _ in range(B)]
    for b in range(B):
        r = L[b] - C[b]
        if r == 0:  # prompt ends on a block boundary: first token from the prefill
            blk[b, 0] = first_tok[b]
            gen[b, 0] = False
            answer[b].append(first_tok[b])
            if first_tok[b] == stop_id:
                answer[b].pop()
                finished[b] = stopped[b] = True
        else:
            blk[b, :r] = torch.tensor(prompts[b][C[b] :])
            gen[b, :r] = False
    blk, gen = blk.to(dev), gen.to(dev)
    base = torch.tensor(C, device=dev)  # row coordinate of the current block's first position
    active = [b for b in range(B) if not finished[b]]

    ar = torch.arange(BLOCK, device=dev)
    full_mask = torch.ones((1, BLOCK, BLOCK), dtype=torch.bool, device=dev)
    while active:
        idx = torch.tensor(active, device=dev)
        b_blk, b_gen = blk[idx], gen[idx]
        is_mask = b_blk == mask_id
        # stop condition: a stop token in the generated part of the block with no mask before the first one
        is_stop = (b_blk == stop_id) & b_gen
        has_stop = is_stop.any(-1)
        first_stop = torch.where(has_stop, is_stop.float().argmax(-1), BLOCK)
        mask_before = (is_mask & (ar[None] < first_stop[:, None])).any(-1)
        stop_now = (has_stop & ~mask_before).tolist()
        # answer length so far: completed blocks + the leading filled generated positions of this block
        lead = torch.where(is_mask, ar[None], BLOCK).min(-1).values  # first mask position (BLOCK if none)
        lead_gen = ((ar[None] < lead[:, None]) & b_gen).sum(-1).tolist()
        full = (~is_mask.any(-1)).tolist()

        keep = []
        for j, b in enumerate(active):
            if stop_now[j]:
                g = b_blk[j][b_gen[j]].tolist()
                answer[b].extend(g[: g.index(stop_id)])
                finished[b] = stopped[b] = True
            elif max_answer_tokens is not None and len(answer[b]) + lead_gen[j] >= max_answer_tokens:
                g = b_blk[j][b_gen[j]].tolist()
                answer[b].extend(g[: lead_gen[j]])
                finished[b] = True
            else:
                keep.append(j)
        if len(keep) < len(active):
            kt = torch.tensor(keep, device=dev, dtype=torch.long)
            cache = cache.select(kt) if keep else None
            active = [active[j] for j in keep]
            if not active:
                break
            idx, b_blk, b_gen, is_mask = idx[kt], b_blk[kt], b_gen[kt], is_mask[kt]
            full = [full[j] for j in keep]

        n = len(active)
        commit_rows = torch.tensor(full, device=dev)
        pos = base[idx][:, None] + ar[None]
        adv = torch.where(commit_rows, BLOCK, 0)
        # logits needed: shifted predictions for the current sub-block, and the last position for commits
        first_mask = torch.where(is_mask, ar[None], BLOCK).min(-1).values
        sub = torch.clamp(first_mask // SUB, max=BLOCK // SUB - 1)  # current sub-block per row
        sub_pos = sub[:, None] * SUB + torch.arange(SUB, device=dev)[None]  # [n, 8]
        src = torch.clamp(sub_pos - 1, min=0)  # logit for position i is read at i - 1 (position 0 reads itself)
        want = torch.cat([src, torch.full((n, 1), BLOCK - 1, device=dev)], dim=1)
        # logits of all 32 positions (as the reference), then the 8 shifted sub-block ones and the last one
        lg = forward(model, b_blk, pos, cache, full_mask, adv, logits_for="all")
        lg = torch.gather(lg, 1, want[..., None].expand(-1, -1, lg.shape[-1]))  # [n, 9, V]
        stats.calls += 1
        for b in active:
            passes[b] += 1

        x1, commit, p1 = _choose(rule, lg[:, :SUB], torch.gather(is_mask, 1, sub_pos), gens, active, mask_id)
        new_blk = b_blk.clone()
        upd = torch.gather(new_blk, 1, sub_pos)
        upd = torch.where(commit, x1, upd)
        new_blk.scatter_(1, sub_pos, upd)
        nxt = _greedy(lg[:, SUB], mask_id)
        if record_commits:
            p2 = torch.topk(torch.softmax(lg[:, :SUB].float(), -1), 2, dim=-1).values[..., 1]
            msk = torch.gather(is_mask, 1, sub_pos)
            for j, b in enumerate(active):
                if not full[j]:
                    gaps[b].append(_commit_record(p1[j], p2[j], x1[j], commit[j], msk[j], int(sub[j])))

        nxt_l = nxt.tolist()
        commit_l = full
        for j, b in enumerate(active):
            if commit_l[j]:
                g = b_blk[j][b_gen[j]].tolist()
                answer[b].extend(g)
                blocks_done[b] += 1
                t = nxt_l[j]
                if t == stop_id:
                    finished[b] = stopped[b] = True
                elif num_blocks is not None and blocks_done[b] >= num_blocks:
                    answer[b].append(t)  # the reference appends this token, then ends
                    finished[b] = True
                else:
                    answer[b].append(t)
                row_blk = torch.full((BLOCK,), mask_id, dtype=torch.long, device=dev)
                row_blk[0] = t
                new_blk[j] = row_blk
        blk[idx] = new_blk
        gfull = torch.tensor(commit_l, device=dev)
        new_gen = torch.where(gfull[:, None], ar[None] > 0, b_gen)
        gen[idx] = new_gen
        base[idx] = base[idx] + torch.where(gfull, BLOCK, 0)
        # finished rows after a commit leave at the top of the next iteration via `finished`
        still = [j for j, b in enumerate(active) if not finished[b]]
        if len(still) < len(active):
            kt = torch.tensor(still, device=dev, dtype=torch.long)
            cache = cache.select(kt) if still else None
            active = [active[j] for j in still]

    _sync(dev)
    stats.seconds = time.perf_counter() - t_start
    results = []
    for b in range(B):
        toks = answer[b]
        if max_answer_tokens is not None:
            toks = toks[:max_answer_tokens]
        results.append(RowResult(toks, stopped[b], passes[b], gaps[b]))
    return results, stats


def _commit_record(p1, p2, x1, commit, masked, sub) -> dict:
    """One denoising step of one row: for every masked position of the sub-block its offset in the block, top-1
    and top-2 probabilities, greedy token and whether it was committed (for the near-tie analysis)."""
    m = masked.tolist()
    sel = lambda t: [v for v, mm in zip(t, m) if mm]
    return {
        "pos": sel([sub * SUB + i for i in range(SUB)]),
        "p1": [round(v, 6) for v in sel(p1.float().tolist())],
        "p2": [round(v, 6) for v in sel(p2.float().tolist())],
        "tok": sel(x1.tolist()),
        "commit": sel(commit.tolist()),
    }


@torch.no_grad()
def ar_generate(
    model, prompts: list[list[int]], stop_ids: list[int], max_answer_tokens: int
) -> tuple[list[RowResult], BatchStats]:
    """Greedy autoregressive decoding with a key-value cache: one prefill, then one token per pass per row."""
    dev = next(model.parameters()).device
    B = len(prompts)
    L = [len(p) for p in prompts]
    stats = BatchStats()
    _sync(dev)
    t_start = time.perf_counter()
    l_max = max(L)
    cache = RowCache.empty(model, B, l_max + max_answer_tokens + 2)
    ids = torch.full((B, l_max), stop_ids[0], dtype=torch.long)
    for b, p in enumerate(prompts):
        ids[b, : L[b]] = torch.tensor(p)
    ids = ids.to(dev)
    Lt = torch.tensor(L, device=dev)
    pos = torch.arange(l_max, device=dev)[None].expand(B, -1)
    causal = torch.tril(torch.ones(l_max, l_max, dtype=torch.bool, device=dev))
    valid = torch.arange(l_max, device=dev)[None] < Lt[:, None]
    bmask = (causal[None] & valid[:, None, :]) | torch.eye(l_max, dtype=torch.bool, device=dev)[None]
    logits = forward(model, ids, pos, cache, bmask, Lt, logits_for=(Lt - 1)[:, None])
    stats.calls += 1
    tok = logits[:, 0].argmax(-1)
    answer = [[] for _ in range(B)]
    passes = [1] * B
    stopped = [False] * B
    active = list(range(B))
    stop_set = set(stop_ids)
    one = torch.ones((1, 1, 1), dtype=torch.bool, device=dev)
    cur_pos = Lt.clone()
    while True:
        tl = tok.tolist()
        keep = []
        for j, b in enumerate(active):
            if tl[j] in stop_set:
                stopped[b] = True
            else:
                answer[b].append(tl[j])
                if len(answer[b]) < max_answer_tokens:
                    keep.append(j)
        if len(keep) < len(active):
            if not keep:
                break
            kt = torch.tensor(keep, device=dev, dtype=torch.long)
            cache, tok, cur_pos = cache.select(kt), tok[kt], cur_pos[kt]
            active = [active[j] for j in keep]
        n = len(active)
        logits = forward(model, tok[:, None], cur_pos[:, None], cache, one, torch.ones(n, dtype=torch.long, device=dev),
                         logits_for="last")
        stats.calls += 1
        for b in active:
            passes[b] += 1
        tok = logits[:, 0].argmax(-1)
        cur_pos = cur_pos + 1
    _sync(dev)
    stats.seconds = time.perf_counter() - t_start
    return [RowResult(answer[b], stopped[b], passes[b]) for b in range(B)], stats
