# Pack Gemma documents in one pass through Arrow

**opt-gemma** · google/gemma-4-E4B-it · data-processing · Custom E4B measurement with the existing Halo preparation harness.

Team lead: @tamzid2001

Public fork branch for review: `opt-gemma-e4b`.

[Writeup and evidence](https://huggingface.co/spaces/tamzidullah/halo-scout-report)

## What changed and why

Batch 128 raw documents at a time with the fast tokenizer. Reject unusable inputs in the same pass and omit a temporary attention mask the packer discards. The existing packer preserved ordered token IDs and sequence boundaries.

## Result

Median full preparation throughput (input rows/s) · **3477.897958473898 → 4242.861385718529**. One H200 host, CPU preparation only, 16 workers, 100000 ordered FineWeb-Edu documents, BFD 4096, EOS appended. One warmup and three measured trials per side. Fixed input order without sampling.

- Pair 1 · 3490.5232294320917 → 4139.929621196439
- Pair 2 · 3477.897958473898 → 4242.861385718529
- Pair 3 · 3465.1235316539032 → 4289.268250836407
- Scout raw pair 1 · 60.6550748079256 → 59.683676514473284
- Scout raw pair 2 · 60.04202942059442 → 63.13795643481006
- Scout raw pair 3 · 61.557402277623886 → 63.31117442228553
- Scout raw median · 60.6550748079256 → 63.13795643481006

## How to reproduce

Run on one H200 in the Halo image. Allow about 2 minutes.

```bash
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python -c 'import os, subprocess, sys, tempfile
from pathlib import Path
from huggingface_hub import snapshot_download
def call(*args):
    subprocess.run([sys.executable, "scripts/benchmarks/reference/preparation.py", *args], check=True)
p = Path(tempfile.mkdtemp(prefix="sc.",dir="/tmp"))
model = p/"tokenizer"
snapshot_download("google/gemma-4-E4B-it",revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",allow_patterns=["*.json","*.jinja","*.model","*.txt","*.tiktoken"],local_dir=model)
data = p/"data.parquet"
call("fetch",data)
assert "387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5" in Path(str(data)+".sha256").read_text()
for d in ("home","tmp","out"):
    (p/d).mkdir()
cfg=Path("scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml").read_text()
for k,v in [("REF_MODEL_DIR",model),("REF_OUTPUT_DIR",p/"out"),("REF_DATA",data)]:
    cfg=cfg.replace("${"+k+"}",str(v))
(p/"config.yaml").write_text(cfg)
os.environ.update(HALO_DATASET_NUM_PROC="16",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",HOME=str(p/"home"),HF_HOME=str(p/"hf"),TMPDIR=str(p/"tmp"),HF_DATASETS_CACHE=str(p/"cache"),HALO_DATA_ROOT=str(p),REF_OUT=str(p/"result.json"))
call("data-processing",p/"config.yaml")
print((p/"result.json").read_text())'
```

## What it builds on

- https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd
- https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
- https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9

## Limits

Packed HF fast text path only. The secondary 600-row test is dominated by startup costs. No claim about training steps, chat latency, device speed or other tokenizer backends.

## Acknowledgment

- Rules read and accepted by: @tamzid2001, 2026-12-11
