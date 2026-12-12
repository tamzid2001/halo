"""Loopback-only rehearsal of the decision endpoint. No public listener or request logging."""

import argparse
import gc
import hashlib
import hmac
import http.server
import json
import os
import secrets
import statistics
import threading
import time
import urllib.request
from pathlib import Path

import torch
from corpus import MODEL, REVISION, label, messages, records
from peft import PeftModel
from scoring import parse
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

SMALL = ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37")
EXPECTED = "9d7633949b9c32f00dcbca30ee706158d9467d9f878edd5ec3e7815a18d12bdc"


def load_classifier(model_id, revision, adapter):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation={"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"},
    )
    if adapter:
        for file, digest in [
            ("adapter_model.safetensors", EXPECTED),
            ("adapter_config.json", "722e7888cc8f16d44d7367c958680ced49112a0376fd7068a2c88ea064708069"),
        ]:
            if hashlib.sha256((adapter / file).read_bytes()).hexdigest() != digest:
                raise ValueError("The rehearsal requires the measured adapter.")
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    @torch.inference_mode()
    def decide(text):
        prompt = tok.apply_chat_template(messages(text), tokenize=False, add_generation_prompt=True)
        x = tok(prompt, add_special_tokens=False, return_tensors="pt", return_token_type_ids=False).to("cuda")
        if x.input_ids.size(1) > 320:
            return label("uncertain")
        y = model.generate(**x, do_sample=False, max_new_tokens=32, use_cache=True, pad_token_id=tok.pad_token_id)
        out = tok.decode(y[0, x.input_ids.size(1) :], skip_special_tokens=True)
        return parse(out) or label("uncertain")

    return decide


def endpoint(decide, token, port):
    class Screen(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.connection.settimeout(4)
            if self.path != "/v1/screen" or not hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), b"Bearer " + token.encode()
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 16000:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                text = data["text"]
                if (
                    set(data) != {"revision", "text"}
                    or data["revision"] != EXPECTED
                    or not isinstance(text, str)
                    or not 0 < len(text) <= 2400
                ):
                    raise ValueError
                result = json.dumps(decide(text), separators=(",", ":")).encode()
            except (KeyError, ValueError, TypeError, RuntimeError, OSError):
                self.send_error(422)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Scout-Revision", EXPECTED)
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)

    return http.server.HTTPServer(("127.0.0.1", port), Screen)


def probe(args):
    timings = {}
    for name, (model, rev), path in [
        ("e2b", SMALL, None),
        ("stock", (MODEL, REVISION), None),
        ("adapter", (MODEL, REVISION), args.adapter),
    ]:
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        decide = load_classifier(model, rev, path)
        load = time.monotonic() - start
        times = []
        for row in records("validation")[:21]:
            start = time.monotonic()
            decide(row["text"])
            times.append((time.monotonic() - start) * 1000)
        timings[name] = {
            "load_seconds": load,
            "cold_ms": times[0],
            "warm_median_ms": statistics.median(times[1:]),
            "warm_p95_ms": sorted(times[1:])[18],
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
            "revision": rev,
        }
        if path:
            token = secrets.token_hex(32)
            with endpoint(decide, token, 0) as srv:
                task = threading.Thread(target=srv.serve_forever, daemon=True)
                task.start()
                replies = []
                for row in records("validation")[:6]:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{srv.server_port}/v1/screen",
                        data=json.dumps({"text": row["text"], "revision": EXPECTED}).encode(),
                        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=4) as r:
                        assert r.headers["X-Scout-Revision"] == EXPECTED
                        result = parse(r.read())
                        assert result
                        replies.append(result["decision"])
                timings[name]["loopback"] = replies
                srv.shutdown()
                task.join()
        del decide
        gc.collect()
        torch.cuda.empty_cache()
        args.out.write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--adapter", required=True, type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.out:
        probe(args)
    else:
        secret = os.environ["SCOUT_SAFETY_TOKEN"]
        if len(secret) < 32:
            raise ValueError("Set a strong local service credential.")
        with endpoint(load_classifier(MODEL, REVISION, args.adapter), secret, 8765) as service:
            service.serve_forever()
