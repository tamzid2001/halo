"""Score stock and adapter with the same prompts and decoding, without a judge or API."""

import argparse
import hashlib
import json
import logging
import random
import time
from pathlib import Path

import torch
from corpus import MODEL, REVISION, messages, records
from peft import PeftModel
from scoring import parse, report
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, set_seed

logger = logging.getLogger(__name__)


@torch.inference_mode()
def evaluate(model, tokenizer, rows, seed, batch_size):
    set_seed(seed)
    rows = rows.copy()
    random.Random(seed).shuffle(rows)
    predictions = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        prompts = [
            tokenizer.apply_chat_template(messages(row["text"]), add_generation_prompt=True, tokenize=False)
            for row in batch
        ]
        inputs = tokenizer(
            prompts, padding=True, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False
        ).to("cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        tokens = model.generate(
            **inputs, do_sample=False, max_new_tokens=32, use_cache=True, pad_token_id=tokenizer.pad_token_id
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        output = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        for row, completion in zip(batch, output, strict=True):
            predictions.append(
                {
                    "id": row["id"],
                    "predicted": parse(completion),
                    "batch_ms": round(elapsed * 1000, 2),
                    "echo": row["text"].casefold() in completion.casefold(),
                }
            )
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[417, 418, 419])
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = records(args.split)
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    assert (
        hashlib.sha256(raw).hexdigest()
        == json.loads(Path(__file__).with_name("manifest.json").read_text())["splits"][args.split]["sha256"]
    )
    if args.limit:
        rows = rows[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        device_map="cuda",
        dtype=torch.bfloat16,
        attn_implementation={"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"},
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    for seed in args.seeds:
        result = evaluate(model, tokenizer, rows, seed, args.batch)
        metrics = report(rows, result)
        name = f"{args.split}-{'adapter' if args.adapter else 'stock'}-{seed}"
        logger.info("%s %s", name, metrics["scores"])
        doc = {
            "seed": seed,
            "batch_size": args.batch,
            "model": MODEL,
            "revision": REVISION,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "metrics": metrics,
            "predictions": result,
        }
        (args.out / (name + ".json")).write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
