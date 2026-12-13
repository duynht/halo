"""Builds the batches of problems the orchestrator works through, one batch per episode, into data/.

Training batches come from DAPO-Math-17k (open-r1/DAPO-Math-17k-Processed, English), the set Halo's own Gemma 4 maths
recipe trains on. Evaluation batches come from the 2025 and 2026 AIME and February HMMT contests as MathArena
publishes them. Only problems with an integer answer are kept, so grading is exact. A training problem whose text
matches an evaluation problem after normalisation is dropped, and so is a repeated training problem.

    python build_data.py      data/swarm_train.jsonl, data/swarm_eval.jsonl, and data/swarm/ with both as its
                              train and test splits, the folder the training config reads
    python build_data.py --batch-size 4 --train-batches 2000
"""

import argparse
import json
import random
import re
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

TRAIN_SET = ("open-r1/DAPO-Math-17k-Processed", "en", "prompt", "solution")
EVAL_SETS = ("MathArena/aime_2025", "MathArena/aime_2026", "MathArena/hmmt_feb_2025", "MathArena/hmmt_feb_2026")
INTEGER = re.compile(r"^-?\d+$")


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def integer_problems(rows, problem_key: str, answer_key: str, source: str) -> list[dict]:
    problems = []
    for row in rows:
        answer = str(row[answer_key]).strip()
        if INTEGER.match(answer):
            problems.append({"problem": str(row[problem_key]).strip(), "answer": answer, "source": source})
    return problems


def batches(problems: list[dict], size: int, count: int | None, rng: random.Random) -> list[dict]:
    """``count`` batches drawn at random, or with ``count`` None every problem once, in batches of ``size``."""
    if count is None:
        order = problems[:]
        rng.shuffle(order)
        groups = [order[i : i + size] for i in range(0, len(order) - size + 1, size)]
    else:
        groups = [rng.sample(problems, size) for _ in range(count)]
    rows = []
    for index, group in enumerate(groups):
        batch = [{"id": f"P{i + 1}", **p} for i, p in enumerate(group)]
        rows.append({"prompt": f"Batch {index}", "problems": json.dumps(batch)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--train-batches", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    rng = random.Random(args.seed)

    evaluation = []
    for name in EVAL_SETS:
        evaluation += integer_problems(load_dataset(name, split="train"), "problem", "answer", name)
    held_out = {normalise(p["problem"]) for p in evaluation}

    name, config, problem_key, answer_key = TRAIN_SET
    seen, training, dropped = set(), [], 0
    for p in integer_problems(load_dataset(name, config, split="train"), problem_key, answer_key, name):
        key = normalise(p["problem"])
        if key in held_out:
            dropped += 1
        elif key not in seen:
            seen.add(key)
            training.append(p)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": batches(training, args.batch_size, args.train_batches, rng),
        "eval": batches(evaluation, args.batch_size, None, rng),
    }
    for split, rows in splits.items():
        with open(out / f"swarm_{split}.jsonl", "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        print(f"{split}: {len(rows)} batches of {args.batch_size}")  # noqa: T201 (the script's output)
    # Halo's environment trainer evaluates on a dataset's test split.
    DatasetDict({"train": Dataset.from_list(splits["train"]), "test": Dataset.from_list(splits["eval"])}).save_to_disk(
        str(out / "swarm")
    )
    print(  # noqa: T201
        f"{len(training)} training problems, {len(evaluation)} evaluation problems, {dropped} training problems "
        "dropped for matching an evaluation problem"
    )


if __name__ == "__main__":
    main()
