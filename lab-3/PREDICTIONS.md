# Pre-registered predictions

Written and committed before the corresponding runs. They are scored in the README next to the measured results.

## Part 1 (written before any GPU decoding)

### GSM8K accuracy of Fast-dLLM v2 1.5B at tau = 0.9 (300 problems, our protocol)

**Prediction: 57% (plausible range 50-63%).**

* The authors report 62.0 for the diffusion model at one token per step (their protocol). Our protocol differs:
  zero-shot chat prompt with the answer in `\boxed{}`, greedy, answers cut at 512 tokens, one extraction rule for
  both models. I expect it to land a few points lower than their number at tau = 1 (about 59%).
* tau = 0.9 commits several tokens per pass when the model is confident. Fast-dLLM v2 Table 3 / Figure 4 show only a
  small loss at 0.9, so I expect about 2 points below tau = 1.0 (59% -> 57%), well inside the +-5.5-point interval of
  one accuracy on 300 problems, i.e. the paired test will probably not separate tau = 0.9 from tau = 1.0.
* The parent Qwen2.5-1.5B-Instruct under the same protocol: about 62%, slightly above the diffusion model (the
  authors' 57.0 for the parent comes from a different protocol, so I do not expect their ordering to hold).

### Ranking of the three fixed-k rules at k = 4

**Prediction: low-confidence > margin > random, with random far below both (more than 15 points).**

* At k = 4 half of an 8-token sub-block is committed per pass. Confidence-ordered rules commit the positions whose
  marginals are nearly deterministic first (punctuation, the continuation of a number, formula tokens), so the
  factorization error stays small. Margin is a close variant of the same idea; on positions where the top-1 is
  high the two orders mostly agree, and low-confidence is the rule the authors (and LLaDA) found best, so I put it
  first, within a couple of points of margin.
* Random order commits positions regardless of how determined they are, so 4 independent samples in a sub-block
  often break the reasoning chain (repeated or contradictory numbers). LLaDA reports 70.0 vs 21.3 at one token per
  step over a 256-token canvas; here the gap should be smaller at k = 1 (the block-causal structure keeps decoding
  roughly left to right inside 32 tokens), but at k = 4 random should still be much worse.
