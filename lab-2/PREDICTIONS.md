# Pre-registered predictions (Part 1)

Written and committed before any selection variant was evaluated (the baseline of the unmodified model and the
calibration had not been run either). They are scored in the README after the experiments.

## Zero-shot ordering by English perplexity (best to worst)

**V4 < V2 < V3 < V1**

* **V4** is the unmodified model, so it is best by construction (close to the published 10.56; our sample is
  the test split of the uncopyrighted Pile, cut to 2,048 tokens per document, so not exactly the same number).
* All three modified variants change **all 24 layers at once** with no training, so I expect every one of them to
  be far worse than V4: perplexity in the hundreds or more, not a few points.
* **V2 (selective delta, static B and C)** second: delta is the gate of the recurrence (how much of the state is
  kept and how strongly the current token is written). With delta still selective, a layer can still decide per
  token whether to reset or keep its state, which is the property the Mamba paper links to selection. The Mamba
  paper (Table 7, models trained from scratch) also ranks selective delta alone (9.81) above selective B alone
  (10.15).
* **V3 (selective B, static delta and C)** third: B selects *what* is written into the state, but with a fixed
  step every token is written with the same strength and the memory decays at a fixed rate per channel, so the
  layer becomes much closer to a fixed exponential moving average.
* **V1 (S4, everything static)** worst: the SSM inside the layer is a fixed convolution; only the gate z, the
  convolution and the projections around it still depend on the input.

Caveat I expect to see: every variant except V4 also has a static C. If the mean of C_k over tokens is small
compared to a typical C_k (calibration ratio near 0), the read-out of the state is almost switched off in V1-V3,
the three variants could then be close to each other, and the ordering between them would be decided by a
small margin.

Same ordering expected for Ukrainian bits per byte, with smaller relative differences, because the model has
seen little Ukrainian and is already poor on it.

## After recovery (30M tokens)

* Same ordering V4 < V2 < V3 < V1 as in Mamba Table 7, with much smaller gaps than at zero-shot (most of the
  damage is recovered quickly because the projections around the SSM adapt).
* V4 (control) changes little from its zero-shot value; short continued training on 30M tokens should not
  improve a model trained on 300B tokens, it may even get slightly worse on English.
