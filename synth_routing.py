"""Replay the reference router inputs from a local Synthetic Factory checkout."""

import argparse
import hashlib
import json
import math
from pathlib import Path

REVISION = "94f7a20a1a437fe615a89a53b3aed39b3e8902cc"
MANIFEST_SHA256 = "1aadf359de00e9217290ba9b28fdae8429e5cb6651166ae89dc8b323c1d122d4"
FIXTURE = Path("tests/fixtures/distillation-run")
BATCH = "moe-router/batch-r01.jsonl"
AUTHORITY = "reference_only"


def featurize(context: str) -> list[float]:
    """Factory's signed character trigrams, normalized before projection."""
    padded = f"  {context}  "
    counts = [0.0] * 48
    for i in range(len(padded) - 2):
        digest = hashlib.blake2b(padded[i : i + 3].encode(), digest_size=8).digest()
        counts[int.from_bytes(digest[:4], "big") % 48] += (
            1 if digest[4] % 2 == 0 else -1
        )
    norm = math.sqrt(sum(x * x for x in counts)) or 1.0
    return [round(x / norm, 9) for x in counts]


def compact_view(features: list[float]) -> list[float]:
    if len(features) != 48:
        raise ValueError("expected 48 source features")
    tail = features[16:]
    stats = (sum(tail) / 32, math.sqrt(sum(x * x for x in tail)), max(tail), min(tail))
    return features[:16] + [round(x, 9) for x in stats]


def split_name(values: tuple[float, ...]) -> str:
    # Factory serializes signed zeros identically before hashing.
    key = ",".join(repr(float(x) if x else 0.0) for x in values)
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return "test" if int.from_bytes(digest[:4], "big") % 100 < 30 else "train"


def check_disjoint(train: dict, test: dict) -> None:
    if train.keys() & test.keys():
        raise ValueError("overlapping IDs")
    if set(train.values()).intersection(test.values()):
        raise ValueError("overlapping compact inputs")


def partition(records):
    """Return train and test mappings from unique IDs to checked compact inputs."""
    train, test = {}, {}
    for record in records:
        uid = record["id"]
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("invalid ID")
        if uid in train or uid in test:
            raise ValueError(f"duplicate ID: {uid}")
        if (
            record["oracle"]["authority"] != AUTHORITY
            or record["result"]["is_llm_teacher"] is not False
            or record["result"]["teacher_grounded"] is not False
        ):
            raise ValueError(f"{uid}: expected reference_only")
        scenario = record["scenario"]
        view = scenario["compact_input"]
        if "context" not in scenario or not isinstance(scenario["context"], str):
            raise ValueError(f"{uid}: expected a string context")
        expected = compact_view(featurize(scenario["context"]))
        if (
            view["feature_dim"] != 48
            or view["compact_dim"] != 16
            or view["features"] != expected
            or any(type(x) not in (int, float) for x in view["features"])
        ):
            raise ValueError(f"{uid}: compact feature mismatch")
        values = tuple(expected)
        destination = test if split_name(values) == "test" else train
        destination[uid] = values
    check_disjoint(train, test)
    return train, test


def verified_bytes(path: Path, digest: str) -> bytes:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name}: SHA-256 mismatch")
    return data


def replay(factory: Path) -> dict:
    root = factory / FIXTURE
    manifest = json.loads(verified_bytes(root / "MANIFEST.json", MANIFEST_SHA256))
    batch = manifest["files"][BATCH]
    data = verified_bytes(root / BATCH, batch["sha256"])
    train, test = partition(json.loads(line) for line in data.splitlines())
    baseline = manifest["baseline"]
    if len(train) + len(test) != batch["records"] or (len(train), len(test)) != (
        baseline["train"],
        baseline["test"],
    ):
        raise ValueError("split counts disagree with pinned manifest")
    return {
        "authority": AUTHORITY,
        "is_llm_teacher": False,
        "factory_revision": REVISION,
        "input_sha256": batch["sha256"],
        "verified_records": batch["records"],
        "feature_dim": 48,
        "compact_values": 20,
        "train": len(train),
        "test": len(test),
        "unique_inputs": len(set(train.values()) | set(test.values())),
        "overlapping_inputs": 0,
        "train_ids": sorted(train),
        "test_ids": sorted(test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", type=Path)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="require identical reports across two reads",
    )
    args = parser.parse_args()
    try:
        report = json.dumps(replay(args.factory), sort_keys=True)
        if args.repeat and report != json.dumps(replay(args.factory), sort_keys=True):
            raise ValueError("reports differ")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(report)


if __name__ == "__main__":
    main()
