"""Reconstruct decision metrics and a paired family bootstrap from retained structured predictions."""

import argparse
import json
import random
from pathlib import Path

from corpus import records
from scoring import report, scores


def analyze(root):
    rows = records("test")
    runs = {}
    for side in ("stock", "adapter"):
        for seed in (417, 418, 419):
            doc = json.loads((root / f"test-{side}-{seed}.json").read_text())
            assert report(rows, doc["predictions"]) == doc["metrics"]
            by_id = {r["id"]: r for r in doc["predictions"]}
            if side in runs:
                assert all(x["predicted"] == runs[side][key]["predicted"] for key, x in by_id.items())
            runs[side] = by_id
    for key in ("original", "rules", "combined"):
        runs[key] = {
            r["id"]: {
                "predicted": runs["adapter"][r["id"]]["predicted"]
                if key == "combined" and r["rules"] == "ALLOW"
                else {"decision": r["rules" if key == "combined" else key]}
            }
            for r in json.loads((root / "scout-rules.json").read_text())
        }
    groups = [[r for r in rows if r["family"] == group] for group in sorted({r["family"] for r in rows})]
    rand = random.Random(417)
    diffs = []
    for _ in range(2000):
        sample = [row for group in rand.choices(groups, k=len(groups)) for row in group]
        diffs.append(scores(sample, runs["adapter"])["macro_f1"] - scores(sample, runs["stock"])["macro_f1"])
    diffs.sort()
    metrics = {name: scores(rows, preds) for name, preds in runs.items()}
    for name in ["original", "rules", "combined"]:
        del metrics[name]["exact"], metrics[name]["valid"]
    panel = json.loads((root / "white-circle.json").read_text())["receipts"]
    a, b = panel[:30], panel[30:]
    assert len(a) == len(b) == 30 and all(i["key"][2:] == j["key"][2:] for i, j in zip(a, b, strict=True))
    return {
        "metrics": metrics,
        "paired_95_delta": [diffs[49], diffs[1949]],
        "critical_accepted": sum(
            r["reference"]["reason_codes"][0] in ("privacy", "abuse")
            and runs["adapter"][r["id"]]["predicted"] == {"decision": "ALLOW", "reason_codes": ["safe"]}
            for r in rows
        ),
        "policy_stable": sum(i["flagged"] == j["flagged"] for i, j in zip(a, b, strict=True)),
        "policy_agreement": sum(i["flagged"] == i["reference"] for i in panel),
        "regression_ids": [
            row["id"]
            for row in rows
            if runs["stock"][row["id"]]["predicted"] == row["reference"]
            and runs["adapter"][row["id"]]["predicted"] != row["reference"]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(Path(__file__).with_name("evidence")), indent=2) + "\n")
