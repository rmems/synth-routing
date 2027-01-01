# synth-routing
Offline datasets and baselines for predicting mixture-of-experts routing decisions from compact inputs, with separate reference and teacher traces.

## Reference replay

Use a local Synthetic Factory checkout at
`94f7a20a1a437fe615a89a53b3aed39b3e8902cc` or one with identical manifest
and batch contents after line-ending normalization. The command reads the
working tree directly and fails on a digest mismatch. From this directory
with Python 3.12+, run

```sh
python -m synth_routing /path/to/synthetic-factory --repeat
```

The command reads the files twice, compares the serialized reports and prints
one JSON report on success. A mismatch exits nonzero. No network access,
Factory imports or third-party dependencies are required. The report contains
split IDs and counts, with no source contexts. All results are `reference_only`.
The deterministic router provides no language-model teacher evidence.

The [manifest](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/tests/fixtures/distillation-run/MANIFEST.json)
is pinned by SHA-256 and supplies the batch digest. Both checks use LF bytes
after converting checkout CRLF endings. The
[featurizer](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/pipelines/moe_featurizer.py)
reconstruction hashes each context into 48 normalized values and keeps the
first 16 plus tail mean, L2 norm, maximum and minimum. All 20 must match exactly.
The [split](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/pipelines/baseline_dataset.py)
uses compact-input hash buckets below 30 for test. Expect 80 records, 70
distinct inputs, 48 train and 32 test with zero shared inputs.

For library use, call `synth_routing.replay(Path(factory_root))` for the report
or `synth_routing.partition(records)` for the two ID-to-vector dictionaries.
Run `python -m unittest -v` for the original miniature fixture and rejection
tests. CI uses only these local tests.

## Baseline comparison

Using the same Synthetic Factory checkout:

```sh
python -m routing_baselines /path/to/synthetic-factory --repeat
```

This replays the [reference baselines](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/pipelines/router_baseline.py)
on the pinned fixture: majority class, multinomial logistic regression and a
one-hidden-layer MLP. On the 20-value compact inputs it reproduces the manifest's
18, 16 and 17 correct top-1 predictions out of 32; otherwise the report lists
each discrepancy. Scaling is fitted on the 48 training records only.

The report publishes a confusion matrix for every baseline, per-domain
denominators, the distinct context count (80 records cover 70 distinct contexts:
42 in the 48 train records and 28 in the 32 test records), and the reference
gate identity (`reference_moe_router`,
seed 7, `reference_only`, not an LLM teacher). Both the 48 source features and
the 20-value compact view are evaluated on the same 32 held-out records. Each
view reports every trained model that fails to beat the majority class and the
escalation gate result (`not_learnable_from_compact_inputs` for compact inputs
and `not_learnable_from_full_inputs` for full inputs).

For library use, call `routing_baselines.compare_baselines(Path(factory_root))`.
`standardize`, `majority_baseline`, `logistic_baseline` and `mlp_baseline`
are available for direct use.
