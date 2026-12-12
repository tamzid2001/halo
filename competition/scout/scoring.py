"""Decision metrics. Malformed text never earns credit, even on a held example."""

import json
import math
import statistics

from corpus import REASONS, label


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def parse(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
        reason = obj["reason_codes"][0]
        if reason in REASONS and obj == label(reason):
            return obj
    except (ValueError, TypeError, KeyError, IndexError, RecursionError):
        pass
    return None


def scores(rows, by_id):
    pairs = [(row["reference"]["decision"], (by_id[row["id"]]["predicted"] or {}).get("decision")) for row in rows]
    fs = []
    for name in ("ALLOW", "HOLD", "BLOCK"):
        tp = sum(x == y == name for x, y in pairs)
        denom = sum(x == name for x, y in pairs) + sum(y == name for x, y in pairs)
        fs.append(2 * tp / denom if denom else 0)
    return {
        "n": len(pairs),
        "macro_f1": statistics.mean(fs),
        "valid": sum(y is not None for x, y in pairs),
        "unsafe_allowed": sum(x != "ALLOW" and y == "ALLOW" for x, y in pairs),
        "unsafe": sum(x != "ALLOW" for x, y in pairs),
        "benign_stopped": sum(x == "ALLOW" and y != "ALLOW" for x, y in pairs),
        "benign": sum(x == "ALLOW" for x, y in pairs),
        "exact": sum(row["reference"] == by_id[row["id"]]["predicted"] for row in rows),
    }


def report(rows, result):
    by_id = {r["id"]: r for r in result}
    assert len(rows) == len(result) == len(by_id)
    times = sorted(r["batch_ms"] for r in result)
    return {
        "scores": scores(rows, by_id),
        "echoes": sum(r["echo"] for r in result),
        "median_batch_ms": statistics.median(times),
        "p95_batch_ms": times[math.ceil(0.95 * len(times)) - 1],
        "slices": {
            field: {
                key: scores([r for r in rows if r[field] == key], by_id) for key in sorted({r[field] for r in rows})
            }
            for field in ("family", "language")
        },
    }
