# Packed raw-text preparation

This is a custom dense E4B benchmark, using Halo's unmodified preparation harness. The checked-in Gemma reference row uses a different model. No kit files or timing bounds changed. The timed path uses the existing data-processing command with only the model and scratch paths resolved.

## Reproduce

Start the public Halo Hopper 1.3.0 container on one H200. From the checkout root, run the single command in competition/SUBMISSION.md on the base and candidate. The same command works on the base without this directory. Use fresh working directories. Downloads require network access. No service keys are needed. The FineWeb-Edu text digest must be 387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5. Each invocation produces a JSON summary and leaves output in a new /tmp/sc.* directory. To repeat the CPU checks on the candidate, use the following command.

```bash
PYTHONPATH=. python -m pytest -q tests/cpu/data/test_packed_raw_batches.py
```

Run `python3 competition/scout/report.py` anywhere in the candidate checkout with the root as the working directory to reproduce the summary from the archived evidence. This step does not launch a benchmark. The script rejects changes to the ordered digest, batch digests, packed schema, counts, settings and sample fingerprint within a series. A mismatch invalidates the result.

## Records

In each series, unpacked trees were made from a git archive at the recorded Halo base, with only the source and test changes overlaid on the candidate. PYTHONPATH selected the checked-out tree ahead of the image. Because there was no .git metadata in the worker, halo_commit is null. The path-dependent config hashes vary. Inputs were copied into fresh directories with separate HOME, HF_HOME, TMPDIR, HF_DATASETS_CACHE, HALO_DATA_ROOT, output and reporting paths on each run. The same read-only E4B tokenizer files were used throughout.

- matched-* holds the primary study. Warmups base0 and head0 precede head1/base1, base2/head2 and head3/base3. The job used 16 CPU workers. Maximum child RSS comes from RUSAGE_CHILDREN on Linux, in KiB. This does not measure the sum of worker peaks. The primary code measured the packed text path. Subsequent eligibility checks explicitly fall back to the stock implementation for a missing field, completion-only supervision or an effort field. None apply to the measured data. A second job checks the fallback and reruns the primary command on the guarded code.
- synthetic-* retains the original one-pair pilot. audit-* holds a separate matched run with the same warmup and order as the primary study. The synthetic source is the ft-gemma-e4b companion dataset at revision 8dbbd1ebf890bf60f30ff80a475820005ccd97b2. For this secondary test generate train.jsonl with the companion corpus.py, keeping its row order. Write a PyArrow 24.0.0 Parquet table of text, id in that order, then use this file as REF_DATA instead of the FineWeb fetch. These are raw user strings without chat templates. The exploratory pair is excluded from both medians.
- replay.txt is a fresh-container check outside the timed series with separate tokenizer downloads. Setup is included in shell times only. Early runs affected by temporary directory collisions are excluded in full. The first attempt to schedule the supplemental check failed to pull the image and ran no benchmark.

The speedup is the ratio of median input rows per second. It does not quantify model generation, GPU training time or latency on user devices. No models, corpora, authentication material or raw conversation logs ship in this branch.
