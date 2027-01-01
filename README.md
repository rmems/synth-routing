# synth-routing

Offline datasets and baselines for predicting mixture-of-experts routing decisions from compact inputs, with separate reference and teacher traces.

This repository covers the routing experiments of the Synthetic Data Factory. The current implementation is the held-out context-family evaluation from issue #4 (RM-3000): it compares fixed learned expert predictors against the majority-class reference baseline on a split frozen by context family, so repeated prompt templates cannot straddle train and test.

## Offline run

Everything below uses the Python standard library only (Python 3.11+). Run from the repository root.

```bash
# unit tests
python3 -m unittest discover -s tests -t . -v

# leak check + evaluation on the original miniature fixture
python3 -m synth_routing leak-check fixtures/miniature_records.jsonl
python3 -m synth_routing evaluate fixtures/miniature_records.jsonl --seeds 5

# evaluate the 80-row reference fixture from a synthetic-factory checkout
python3 -m synth_routing evaluate /path/to/synthetic-factory/tests/fixtures/distillation-run/moe-router/batch-r01.jsonl --seeds 10
```

The reference fixture is pinned in `rmems/synthetic-factory` at commit `94f7a20a1a437fe615a89a53b3aed39b3e8902cc` (`tests/fixtures/distillation-run/moe-router/batch-r01.jsonl`, sha256 `c6413c2fa3e8128c766cdbc12fbec7b06ebf527808b4ab0979a36e76397b97dd`, 80 records). Source data stays in Factory; this repository only reads a local checkout path.

`--seeds N` draws family-split seeds 0..N-1. `--holdout-families a,b` freezes one split with an explicit holdout. `--output report.json` also writes the report to a file; the report on stdout is deterministic for a fixed input and seed list.

`fixtures/miniature_records.jsonl` is an original miniature fixture (synthetic templates, synthetic labels, no teacher identity) built by `scripts/build_miniature_fixture.py`. It exists so tests and the offline command work without a Factory checkout.

## What the experiment does

**Context family.** A context family is the prompt template a context was instantiated from; contexts that differ only in noun, adjective or digit slots belong to the same family. The ten reference templates from the Factory generator are pinned in `synth_routing/families.py`, and a record may declare `scenario.context_family` directly (the miniature fixture does this). A declaration that conflicts with the reference template a context matches is refused, so partially annotated data cannot split one repeated template across families. Records that match no known template fall back to a normalized skeleton with digits and known reference slot words masked.

**Frozen split.** `freeze_family_split` assigns whole families to train or test before any scaler or model is fitted, using a family-level draw from the seed. The split digest is a sha256 over the seed, fraction, family sides and record ids. Validation refuses a split where any family straddles it, where ids are missing or duplicated across sides, or where the digest does not match.

**Leak check.** `leak-check` (and every `evaluate` run) copies one training record's context onto the test side under a new record id and confirms validation rejects the resulting split; the run fails if the deliberately leaked examples pass.

**Models.** Fixed-hyperparameter baselines carried over from the Factory reference implementation (`pipelines/router_baseline.py` at the pinned commit): a majority-class reference baseline, multinomial logistic regression (120 iterations, learning rate 0.5, L2 1e-4) and a one-hidden-layer tanh MLP (hidden 12, 120 iterations, learning rate 0.3, seed 17). Scaling is fitted on the training split only. Hyperparameters are not tuned on the held-out side.

**Scores.** Top-1 accuracy is the model's most probable expert against the record's labelled top-1 expert (the oracle's modal top-1 across layers). Top-k overlap is, per record, the fraction of the model's top-k experts that each recorded layer's top-k experts also contain, averaged over layers. Results are reported per split seed and aggregated (mean, sample std, normal-approximation 95% interval), separately by source (the record's `scenario.domain`).

**Reference gate.** For each learned model and seed, lift over majority must clear `max(min_lift, two Agresti-Coull standard errors of the model's test accuracy)` with at least 20 held-out records, mirroring the reference escalation gate. Gate inputs are validated: `--min-lift` must be finite and non-negative, `--min-test-records` and `--seeds` must be positive integers, and `--holdout-fraction` must be between 0 and 1. `--output` refuses any path that refers to the input records file.

**Real-model transfer.** `real_model_transfer` is decided by the held-out records that were actually scored, not by flags elsewhere in the corpus. It stays `unmeasured` until an authoritative teacher trace is present on the held-out side: a record counts as teacher evidence only when `result.teacher_grounded` and `result.is_llm_teacher` are genuine booleans set to `true` and `oracle.authority` is `authoritative`. No live model is called by this repository.

## Results

[REPORT.md](docs/REPORT.md) records the canonical offline run against the pinned 80-row reference fixture and the miniature fixture.
