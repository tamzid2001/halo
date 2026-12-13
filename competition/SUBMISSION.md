# When public prompts need an edit

**ft-gemma** · google/gemma-4-E4B-it · post-training · White Circle checked the independent panel.

Team lead: @tamzid2001

Public fork branch for review: `ft-gemma-e4b`.

[Writeup and evidence](https://huggingface.co/spaces/tamzidullah/halo-scout-report) · [Public post](https://x.com/tamzid_ullah/status/2131816323265298570)

## What changed and why

Train a text-attention LoRA with Halo SFT to classify proposed public posts as ALLOW, HOLD or BLOCK. A strict parser rejects malformed decisions. The adapter reduced unsafe approvals but confused requests to remove confidential fields with requests to expose them.

## Result

Public decision macro F1 (fraction) · **0.5530059762733031 → 0.9665831244778613**. One H200, bf16, rank 16, training batch 8, length 320, seed 417. Three matched orderings of the same 300 held-out synthetic items, greedy decoding, batch 24, 32 new tokens. Invalid output earns no credit.

- Order 417 · 0.5530059762733031 → 0.9665831244778613
- Order 418 · 0.5530059762733031 → 0.9665831244778613
- Order 419 · 0.5530059762733031 → 0.9665831244778613

## How to reproduce

Run on one H200 in the Halo image. Allow about 4 minutes.

```bash
bash competition/scout/reproduce.sh
```

## What it builds on

- https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd
- https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c

## Limits

Ten synthetic families. Unsafe approvals fell from 97/200 to 0/200 but benign stops rose from 1/100 to 10/100, above the 5% limit. No production rollout, independent human review, mobile export or device test.

## Acknowledgment

- Rules read and accepted by: @tamzid2001, 2026-12-11
