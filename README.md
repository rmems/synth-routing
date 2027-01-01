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
