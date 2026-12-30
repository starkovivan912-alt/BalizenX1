# Raw datasets

Place downloaded source datasets in this directory.

For Dolly 15K, the original source file is expected at:

`databricks-dolly-15k.jsonl`

Keep raw source files unchanged. They are ignored by Git by default; do not commit large third-party datasets unless their license and repository policy have been checked.

## Prepare Dolly for BalizenX1

From the repository root, run:

```bash
python -m balizen.prepare_dolly
```

The converter reads the original JSONL and writes BalizenX1-compatible `prompt`/`response` files to `data/processed/dolly/`. It combines a non-empty Dolly context with its instruction, removes exact duplicate prompt/response pairs, and creates a deterministic 98% train / 2% validation split (seed 42).

The source file is never modified. Review the upstream dataset license before redistributing either the original or processed data.
