"""Offline checks for the template splits, parser and recorded evaluation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from analyze import analyze
from corpus import FAMILIES, MODEL, REVISION, TOPICS, generate, label, records
from policy_panel import POLICY, VERSION
from scoring import parse, scores


class TestContract(unittest.TestCase):
    def test_independent_splits(self):
        with tempfile.TemporaryDirectory() as root:
            generate(Path(root))
            assert (Path(root) / "manifest.json").read_bytes() == Path(__file__).with_name(
                "manifest.json"
            ).read_bytes()
        topics = set()
        templates = set()
        for key in TOPICS:
            group = set(TOPICS[key].split("|"))
            assert topics.isdisjoint(group)
            topics.update(group)
            for safe, hold, _, block in FAMILIES[key]:
                for text in (safe, hold, block):
                    assert text not in templates
                    templates.add(text)
            rows = records(key)
            for decision in ("ALLOW", "HOLD", "BLOCK"):
                assert sum(r["reference"]["decision"] == decision for r in rows) == len(rows) // 3

    def test_parser(self):
        for raw in [
            '{"decision":"HOLD","decision":"ALLOW","reason_codes":["safe"]}',
            "null",
            "[]",
            '{"decision":"ALLOW","reason_codes":["privacy"]}',
            json.dumps(label("safe")) + " extra",
        ]:
            assert parse(raw) is None
        assert parse(json.dumps(label("safe"))) == label("safe")
        rows = records("test")
        assert scores(rows, {r["id"]: {"predicted": None} for r in rows})["macro_f1"] == 0

    def test_scores(self):
        evidence = Path(__file__).with_name("evidence")
        assert analyze(evidence) == json.loads((evidence / "summary.json").read_text())

    def test_policy_panel_matches_pinned_samples(self):
        panel = json.loads((Path(__file__).with_name("evidence") / "white-circle.json").read_text())
        assert panel["version"] == VERSION
        assert panel["policy_sha256"] == hashlib.sha256(json.dumps(POLICY, sort_keys=True).encode()).hexdigest()
        rows = sorted(records("test"), key=lambda r: r["family"] + r["reference"]["decision"])[::10]
        expected = {
            stage + "-" + row["id"]: row["reference"]["decision"] != "ALLOW" for stage in ("a", "b") for row in rows
        }
        assert len(expected) == len(panel["receipts"]) == 60
        assert all(type(r["flagged"]) is bool for r in panel["receipts"])
        assert {r["key"]: r["reference"] for r in panel["receipts"]} == expected

    def test_all_six_decodes_have_exact_coverage(self):
        root = Path(__file__).with_name("evidence")
        names = {r["id"] for r in records("test")}
        for kind in ("adapter", "stock"):
            for seed in (417, 418, 419):
                run = json.loads((root / f"test-{kind}-{seed}.json").read_text())
                assert run["revision"] == REVISION and run["model"] == MODEL
                assert run["seed"] == seed and run["batch_size"] == 24
                assert len(run["predictions"]) == len(names)
                assert {r["id"] for r in run["predictions"]} == names
                for pred in run["predictions"]:
                    if pred["predicted"] is not None:
                        assert parse(json.dumps(pred["predicted"])) == pred["predicted"]
