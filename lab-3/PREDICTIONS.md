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

## Part 2 (written before any readout was trained or evaluated)

### Ranking of R0-R2 by flip rate under reversed option order (highest first)

**Prediction: R0 > R2 > R1** (and R3 at about 0, by construction).

* **R0** (zero-shot letters on a 0.6B model) should flip most: small models carry a strong prior for particular
  letters (Zheng et al. 2024), and with 8 BANKING77 options that are close paraphrases of each other the letter
  prior decides many near-ties. I expect a flip rate of 20-35%.
* **R2** (pointer head, causal mask): option k only sees the options before it, so the representation h_k of the
  same option changes with its position; training on one random order per item reduces but cannot remove this.
  I expect 5-10%.
* **R1** (bidirectional option block): every marker sees all options, so the only source of order dependence left
  is the rotary positions inside the block; I expect the lowest flip rate of the three, 2-6%.

### Ranking of R0-R3 by accuracy on the 17 held-out BANKING77 intents (highest first)

**Prediction: R3 > R1 > R2 > R0.**

* **R3** asks the language model a yes/no question about the option text and reads the answer through the frozen
  output layer: the decision goes through the same path for seen and unseen label names, so it should lose the least
  when the label set changes.
* **R1** also reads the option text in context, but scores it with a head trained only on 60 label names; I expect a
  moderate drop.
* **R2** learns two new 1024 -> 256 projections from scratch; a pointer over option states fitted on 60 labels is the
  most likely to memorise their surface forms, so it should drop most among the trained readouts.
* **R0** is untrained and weak at 0.6B on 8 similar options; it is last on both seen and held-out intents, but it
  has no seen/held-out gap of its own (only the difference between the two distractor pools).

### Calibration

A temperature fitted on seen English intents should transfer reasonably to held-out English intents (ECE within a
few points of the seen-intent ECE) but not to the Ukrainian reviews, where the label set, language and class
balance all change; I expect UAReviews ECE after the temperature to remain above 10 points for every readout.
