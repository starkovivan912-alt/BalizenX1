"""Prepare the Databricks Dolly 15K JSONL dataset for BalizenX1 SFT."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Dolly 15K into BalizenX1 dialogue JSONL.")
    parser.add_argument(
        "--input",
        default="data/raw/databricks-dolly-15k.jsonl",
        help="Path to the untouched Dolly source JSONL.",
    )
    parser.add_argument("--output-dir", default="data/processed/dolly")
    parser.add_argument("--validation-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.validation_ratio < 0.5:
        raise ValueError("--validation-ratio must be between 0 and 0.5.")

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    examples: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    skipped = 0

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {source}:{line_number}: {exc}") from exc

            instruction = row.get("instruction")
            response = row.get("response")
            context = row.get("context", "")

            if not isinstance(instruction, str) or not isinstance(response, str):
                skipped += 1
                continue
            if not isinstance(context, str):
                context = str(context)

            instruction = instruction.strip()
            response = response.strip()
            context = context.strip()
            if not instruction or not response:
                skipped += 1
                continue

            prompt = instruction
            if context:
                prompt += "\n\nКонтекст:\n" + context

            key = (prompt, response)
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            examples.append({"prompt": prompt, "response": response})

    if len(examples) < 2:
        raise ValueError(f"Not enough valid unique examples: {len(examples)}")

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    validation_count = max(1, round(len(examples) * args.validation_ratio))
    validation = examples[:validation_count]
    training = examples[validation_count:]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "validation.jsonl"

    def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(train_path, training)
    write_jsonl(val_path, validation)

    report = {
        "source": str(source),
        "license": "CC BY-SA 3.0 (verify upstream terms before redistribution)",
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
        "valid_unique_examples": len(examples),
        "train_examples": len(training),
        "validation_examples": len(validation),
        "skipped_or_duplicate_examples": skipped,
        "train_file": str(train_path),
        "validation_file": str(val_path),
    }
    (output_dir / "preparation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Source: {source}")
    print(f"Valid unique examples: {len(examples):,}")
    print(f"Train: {len(training):,} -> {train_path}")
    print(f"Validation: {len(validation):,} -> {val_path}")
    print(f"Skipped/duplicates: {skipped:,}")
    print(f"Report: {output_dir / 'preparation_report.json'}")


if __name__ == "__main__":
    main()
