"""Recompute the paired results from the preparation harness, including parity and excluded warmups."""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).with_name("evidence")
ORDER = ("base0", "head0", "head1", "base1", "base2", "head2", "head3", "base3")


def load(tag):
    return json.loads((ROOT / f"{tag}.json").read_text())


def check(ref, candidate):
    for field in (
        "mode",
        "versions",
        "env",
        "tokenizer_sha256",
        "tokenizer_backend",
        "input_rows",
        "output_rows",
        "output_columns",
        "output_tokens",
        "digest_columns",
        "batch_digests",
        "content_sha256",
        "workers",
        "cpus_pinned",
        "packing_strategy",
        "max_length",
        "script",
    ):
        if ref[field] != candidate[field]:
            raise ValueError(f"Parity failure in {field}")
    if ref["sample"]["file_sha256"] != candidate["sample"]["file_sha256"] or candidate["cgroup_outside_run"]:
        raise ValueError("Unmatched inputs or processes outside the trial")


def series(prefix, expected, rss=None):
    trials = {tag: load(prefix + tag) for tag in ORDER}
    baseline = trials["base0"]
    if baseline["content_sha256"] != expected:
        raise ValueError("Unexpected ordered content digest")
    for trial in trials.values():
        check(baseline, trial)
    result = {}
    for side in ("base", "head"):
        tags = [side + str(i) for i in (1, 2, 3)]
        rows = [trials[tag] for tag in tags]
        rates = [r["input_rows_per_second"] for r in rows]
        result[side] = {
            "rows_s": rates,
            "median_rows_s": statistics.median(rates),
            "seconds": [r["total_s"] for r in rows],
            "median_seconds": statistics.median(r["total_s"] for r in rows),
            "median_cpu_seconds": statistics.median(r["cpu_seconds"] for r in rows),
        }
        if rss:
            result[side]["max_process_rss_kib"] = max(rss[t] for t in tags)
    result["speedup"] = result["head"]["median_rows_s"] / result["base"]["median_rows_s"]
    return result


def summarize():
    result = series(
        "matched-", "b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1", load("max-rss-kib")
    )
    result["audit"] = series("audit-", "2549a5f72c9531a344bbf4757ec743ae97d7d586248593d82a1a8684dce4db9f")
    small = [load("synthetic-" + side) for side in ("base", "head")]
    check(*small)
    assert small[0]["input_rows"] == 600
    result["secondary_rows_s"] = [r["input_rows_per_second"] for r in small]
    return result


if __name__ == "__main__":
    json.dump(summarize(), sys.stdout, indent=2)
    sys.stdout.write("\n")
