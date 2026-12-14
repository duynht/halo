"""Summarizes the evaluations in a folder: the eval-<model>-seed<seed>.json files that scripts/evaluate.sh writes with
--output_path. For each model it prints the score of each seed and their mean, and the swarm metrics. With two models
it also compares them batch by batch: each batch's score averaged over the seeds, the mean difference over the
batches, and a 95% bootstrap interval for it.

    python summarize.py results/final base ckpt35
"""

import json
import random
import statistics
import sys
from pathlib import Path

METRICS = [
    "swarm/submitted",
    "swarm/calls",
    "swarm/spent",
    "swarm/parallel_share",
    "swarm/python_runs",
    "swarm/failed_calls",
    "swarm/critical_steps",
    "pool/nebius-lightning/calls",
    "pool/nebius-gpt-oss/calls",
    "pool/nebius-deepseek/calls",
    "pool/openrouter-gemma/calls",
]


def load(folder: Path) -> dict[str, dict[str, dict[str, dict]]]:
    """Each model's episodes' metrics, by seed and by batch, a batch named by the user message that states it."""
    runs: dict[str, dict[str, dict[str, dict]]] = {}
    for path in sorted(folder.glob("eval-*-seed?.json")):
        model, seed = path.stem.removeprefix("eval-").rsplit("-seed", 1)
        episodes = [e["samples"][0]["trajectory"] for e in json.loads(path.read_text())]
        runs.setdefault(model, {})[seed] = {
            next(m["content"] for m in t["messages"] if m["role"] == "user"): t["info"]["swarm_metrics"]
            for t in episodes
        }
    return runs


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/final")
    runs = load(folder)
    for model, seeds in runs.items():
        scores = [statistics.mean(m["outcome/score"] for m in seeds[s].values()) for s in sorted(seeds)]
        rounded = [round(x, 3) for x in scores]
        print(f"{model}: seeds {sorted(seeds)}, scores {rounded}, mean {statistics.mean(scores):.3f}")  # noqa: T201
        for key in METRICS:
            values = [round(statistics.mean(m.get(key, 0.0) for m in seeds[s].values()), 3) for s in sorted(seeds)]
            print(f"  {key}: {values}")  # noqa: T201
    if len(sys.argv) > 3:
        base, trained = runs[sys.argv[2]], runs[sys.argv[3]]
        batches = sorted(next(iter(base.values())))

        def per_batch(seeds: dict[str, dict[str, dict]]) -> list[float]:
            return [statistics.mean(seeds[s][b]["outcome/score"] for s in seeds) for b in batches]

        gains = [t - b for b, t in zip(per_batch(base), per_batch(trained), strict=True)]
        rng = random.Random(0)
        means = sorted(statistics.mean(rng.choices(gains, k=len(gains))) for _ in range(10000))
        print(  # noqa: T201
            f"{sys.argv[3]} minus {sys.argv[2]}, per batch over the seeds: mean {statistics.mean(gains):+.3f}, "
            f"95% bootstrap [{means[250]:+.3f}, {means[9750]:+.3f}], better {sum(g > 0 for g in gains)}, "
            f"worse {sum(g < 0 for g in gains)}, equal {sum(g == 0 for g in gains)} of {len(gains)} batches"
        )


if __name__ == "__main__":
    main()
