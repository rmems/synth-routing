# Held-out context-family evaluation — run report

Issue RM-3000 (rmems/synth-routing#4). Produced by the offline commands in the
[README](../README.md); the report JSON on stdout is deterministic for a fixed
input and seed list.

## Fixtures

| Fixture | Records | Context families | Sources | Provenance |
| --- | ---: | ---: | ---: | --- |
| reference fixture (80 rows, pinned Factory commit) | 80 | 10 | 9 | reference_only; is_llm_teacher: false, teacher_grounded: false |
| fixtures/miniature_records.jsonl (original synthetic miniature) | 20 | 4 | 4 | reference_only; is_llm_teacher: false, teacher_grounded: false |

The reference fixture is `tests/fixtures/distillation-run/moe-router/batch-r01.jsonl`
from `rmems/synthetic-factory@94f7a20a1a437fe615a89a53b3aed39b3e8902cc`
(sha256 `c6413c2fa3e8128c766cdbc12fbec7b06ebf527808b4ab0979a36e76397b97dd`).

## Canonical split (reference fixture, seed 0)

- Split key: `context_family`, frozen before fitting: true
- Digest: `2a8dda190fb2ef7304ec4644606bac9f53779122b491df4b5bec4692d9475746`
- Train: 56 records across 7 families: template-00, template-02, template-03, template-04, template-05, template-06, template-09
- Test: 24 records across 3 families: template-01, template-07, template-08
- Families straddling the split: none (split validation passed)
- Deliberately leaked example rejected: true — copied template-00 record `mr-11-0000#leaked-copy` onto the test side; validator problems: context families straddle the split (leak): template-00; context family 'template-00' is declared train but has test records

## Aggregate across 10 family-split seeds (reference fixture)

| Model | Top-1 mean ± std [95% CI] | Top-k overlap mean ± std [95% CI] | Lift over majority | Seeds clearing reference gate |
| --- | --- | --- | --- | ---: |
| majority class | 0.396 ± 0.161 [0.296, 0.496] | 0.199 ± 0.085 [0.146, 0.252] | — | — |
| logistic regression | 0.296 ± 0.089 [0.241, 0.351] | 0.270 ± 0.082 [0.220, 0.321] | -0.100 | 0 |
| MLP | 0.312 ± 0.099 [0.251, 0.374] | 0.286 ± 0.076 [0.239, 0.333] | -0.083 | 0 |

Reference gate: lift over majority must clear `max(min_lift=0.05, two Agresti-Coull`
`standard errors of the model's test accuracy)` with at least 20 held-out records.
Each split seed holds out 24 records (3 of 10 families), so the record floor is met.

## Per seed (reference fixture)

| Seed | Test families | Test records | Majority top-1 | Logistic top-1 | MLP top-1 | Majority overlap | Logistic overlap | MLP overlap |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | template-01, template-07, template-08 | 24 | 0.417 | 0.375 | 0.375 | 0.286 | 0.302 | 0.245 |
| 1 | template-06, template-08, template-09 | 24 | 0.500 | 0.250 | 0.500 | 0.219 | 0.240 | 0.333 |
| 2 | template-03, template-05, template-09 | 24 | 0.458 | 0.458 | 0.333 | 0.339 | 0.219 | 0.245 |
| 3 | template-01, template-05, template-06 | 24 | 0.750 | 0.292 | 0.333 | 0.255 | 0.297 | 0.234 |
| 4 | template-00, template-02, template-08 | 24 | 0.417 | 0.333 | 0.375 | 0.161 | 0.339 | 0.339 |
| 5 | template-01, template-02, template-03 | 24 | 0.375 | 0.333 | 0.333 | 0.255 | 0.380 | 0.370 |
| 6 | template-03, template-05, template-08 | 24 | 0.250 | 0.167 | 0.167 | 0.068 | 0.203 | 0.240 |
| 7 | template-01, template-03, template-08 | 24 | 0.208 | 0.208 | 0.208 | 0.125 | 0.177 | 0.172 |
| 8 | template-02, template-08, template-09 | 24 | 0.375 | 0.333 | 0.292 | 0.161 | 0.385 | 0.422 |
| 9 | template-03, template-08, template-09 | 24 | 0.208 | 0.208 | 0.208 | 0.120 | 0.161 | 0.260 |

## Separately by source (reference fixture, across seeds)

| Source | Seeds present | Records per seed | Majority top-1 | Logistic top-1 | MLP top-1 | Majority overlap | Logistic overlap | MLP overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code_python | 3 | 8.0 | 0.500 | 0.375 | 0.375 | 0.156 | 0.594 | 0.568 |
| code_rust | 5 | 8.0 | 0.000 | 0.000 | 0.000 | 0.128 | 0.150 | 0.194 |
| config | 7 | 8.0 | 0.000 | 0.018 | 0.054 | 0.065 | 0.134 | 0.223 |
| dialogue | 1 | 8.0 | 0.625 | 0.500 | 0.500 | 0.328 | 0.453 | 0.312 |
| math | 3 | 8.0 | 0.750 | 0.500 | 0.375 | 0.167 | 0.302 | 0.250 |
| prose | 5 | 8.0 | 0.650 | 0.625 | 0.625 | 0.325 | 0.331 | 0.263 |
| structured | 2 | 8.0 | 0.875 | 0.000 | 0.438 | 0.344 | 0.148 | 0.258 |
| task | 4 | 8.0 | 0.625 | 0.625 | 0.562 | 0.316 | 0.332 | 0.363 |

A source appears only in the seeds whose drawn test families include it, so the
per-source sample is small (1–7 seeds of 8 records each).

## Findings

- On the family-frozen split no learned model beats the majority baseline: mean top-1 is majority 0.396, logistic regression 0.296 and MLP 0.312. Mean lift is negative for both learned models and 0 of 10 seeds clear the reference gate.
- Top-k overlap still favours the learned models (logistic 0.270, MLP 0.286 vs majority 0.199): their top-2 expert sets contain the recorded experts more often even though their top-1 is worse than predicting the majority expert.
- Per source the picture is the same: majority top-1 matches or beats both learned models in every domain except `config`, where both are near zero (majority 0.000, logistic 0.018, MLP 0.054); learned top-1 is 0.000 for `code_rust`. Top-k overlap is the exception: the learned models lead the majority baseline in most sources.
- The reference escalation verdict on the reference fixture is `not_learnable_from_compact_inputs`; the family-frozen split does not change that conclusion, it removes the template leakage the input-hash split allowed.

## Real-model transfer

- Status: `unmeasured` — no independently sourced teacher trace is held out: 0 of 72 scored records are teacher-grounded (0 of 80 corpus records carry authoritative teacher evidence), so prediction on a real model's expert routes is not measured.
- Required to measure it: an independently sourced recorded teacher trace with a pinned model revision, tokenizer, runtime, context digest, layer order, expert count and top-k, held out from fitting.

## Miniature fixture run

`python3 -m synth_routing evaluate fixtures/miniature_records.jsonl --seeds 3`
(original synthetic 20-record fixture, 4 declared families, 4 sources):

- Mean top-1: majority 0.400, logistic 0.300, MLP 0.233; best learned (logistic_regression) beats majority on mean: false.
- Leak self-check rejected the deliberately leaked example: true.
- Real-model transfer: `unmeasured`.

The miniature fixture exists to exercise the pipeline offline and is not a
measurement on reference data.

## Reproducibility

- The split is a pure function of the records, the seed and the holdout fraction; repeated runs produce byte-identical report JSON.
- Scaling is fitted on the training rows of each seed's split only.
- Learned models and hyperparameters are fixed to the reference defaults; nothing is tuned on the held-out side.
- `python3 -m unittest discover -s tests -t .` covers family identity, split determinism, leak rejection, model determinism, metric definitions and the end-to-end report on the miniature fixture.
