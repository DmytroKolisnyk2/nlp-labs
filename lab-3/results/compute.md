# Compute

All GPU work ran on Runpod RTX 4090 24 GB pods (fp16), driven by `remote/runpod_ctl.py`; jobs are `remote/jobs/*.sh`,
run in name order by `remote/agent.py`. Times in UTC, 10 December 2026.

| pod | cloud, location | price | up | result |
|---|---|---|---|---|
| z8o0yhv6dwsgov | community, Taiwan | $0.34/h | 15:30:51-16:21:32 (51 min) | none: environment download at 0.3-1 MB/s, then CUDA failed to initialise on the host; terminated |
| 6drdsotduqrpvc | secure, Romania | $0.89/h | 16:21:33-19:12:05 (2 h 51 min) | every result in this repository |

Runpod balance before and after: $7.67 and $4.82, i.e. $2.85 in all (about $0.29 + $2.54).

Jobs on the second pod (`results/logs/history.jsonl`; a job that ran twice keeps the log of its last run):

| job | seconds | return code | what happened |
|---|---|---|---|
| 010_setup | 1,097 | 1 | environment, models, datasets installed; 19 / 20 tests passed, one fp32 tolerance failed (fixed) |
| 020_p1_smoke_tests | 792 | 0 | five prompts per model; sampler tests against the reference |
| 025_p2 | 1,175 | 1 | data, readout tests, R0 evaluated; R1 out of memory at step 0 |
| 030_p1_sweep | 2,939 | -15 | parent and 8 diffusion configurations on GSM8K; stopped to move to the local environment |
| 026_p2_resume (1st) / 031 (1st) / 040 (1st) | 4 / 6 / 52 | 1 / 1 / -15 | the first local environment was incomplete (an interrupted copy); rebuilt, then rerun |
| 027_local_env | 0 | 0 | marker job (the local environment was built by hand from the same lock file) |
| 026_p2_resume | 2,204 | 0 | R1, R2, R3 (seed 0), analysis, R2 and R3 seed 1 |
| 031_p1_sweep_rest (2nd) | 414 | 1 | remaining 4 GSM8K configurations; HumanEval scoring refused to fork |
| 040_p1_speed | 706 | 0 | all timing runs |
| 031_p1_sweep_rest (3rd) | 74 | 1 | HumanEval scoring refused to fork again (with an older filelock) |
| 035_p2_rerun_R1 | 438 | 0 | R1 seed 0 again with the corrected gradient check |
| 036_p1_humaneval | 192 | 0 | HumanEval for the parent, tau = 1.0 and 0.9, scored in a fresh interpreter |

GPU time of the finished runs (decoding / training only, without model loading):

| run | time |
|---|---|
| GSM8K, 300 problems, batch 16: parent / tau 1.0 / 0.9 / 0.8 / 0.7 / 0.5 | 110 / 150 / 63 / 53 / 47 / 41 s |
| GSM8K: low-confidence k 2, 4 / margin k 2, 4 / random k 1, 2, 4 | 78, 43 / 79, 42 / 147, 80, 44 s |
| HumanEval, 164 problems, batch 16 (decoding + scoring): parent / tau 1.0 / 0.9 | 43 / 77 / 37 s |
| sampler tests (20 reference problems x 3 + batch test) | about 12 min (job 020) |
| speed, 48 problems, 9 measurements + warm-up | 706 s (job 040) |
| Part 2 training, 634 steps: R1 / R2 / R3 seed 0; R2 / R3 seed 1 | 387 / 390 / 400; 386 / 396 s |
| Part 2 evaluation, 6 sets (10,224 decisions): R0 / R1 / R2 / R3 | 32 / 37 / 37 / 43 s |
