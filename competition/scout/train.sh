#!/bin/bash
set -euo pipefail
base=/tmp/scout
export PYTHONPATH="$PWD" HF_HUB_DISABLE_PROGRESS_BARS=1 HALO_DATASET_NUM_PROC=2 TOKENIZERS_PARALLELISM=false
python competition/scout/corpus.py "$base/data"
cmp "$base/data/manifest.json" competition/scout/manifest.json
python - <<'PY'
from datasets import load_dataset
from transformers import AutoTokenizer
from competition.scout.corpus import MODEL, REVISION
import json
src="/tmp/scout/data/"
ds=load_dataset("json",data_files={"train":src+"train.chat.jsonl","test":src+"validation.chat.jsonl"})
ds.save_to_disk("/tmp/scout/train")
tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
spans=[]
for split in ds.values():
    for row in split:
        messages=row['messages']
        raw=tok.apply_chat_template(messages,tokenize=False)
        prefix=tok.apply_chat_template(messages[:1],tokenize=False,add_generation_prompt=True)
        assert raw.startswith(prefix+messages[1]['content']) and prefix.endswith("<|turn>model\n"),repr(raw[-135:])
        ids=tok.encode(raw,add_special_tokens=False)
        assert len(ids)<320
        spans.append(len(ids)-len(tok.encode(prefix,add_special_tokens=False)))
assert min(spans)>1
print('Assistant span including end markers',min(spans),max(spans))
PY
python scripts/training/sft.py competition/scout/sft.yaml "$@"
python - <<'PY'
from pathlib import Path
from shutil import copyfile
root=Path("/tmp/scout/adapter")
latest=max(root.glob("checkpoint-*"),key=lambda p:int(p.name.split("-")[-1]))
for name in ["adapter_model.safetensors","adapter_config.json"]:
    copyfile(latest/name,root/name)
from safetensors import safe_open
with safe_open('/tmp/scout/adapter/adapter_model.safetensors',framework='pt',device='cpu') as f:
    assert f.keys() and all('.language_model.layers.' in k and '.self_attn.' in k and 'lora_' in k for k in f.keys())
    assert any(f.get_tensor(k).abs().max().item()>0 for k in f.keys() if 'lora_B' in k)
    print('Checked updated text attention tensors',len(f.keys()))
PY
