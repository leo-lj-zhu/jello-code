"""Build the paper's category-balanced 1,200-prompt HPDv3 subset."""

import argparse
import json
import random
from pathlib import Path

CATEGORIES = [
    "Animals", "Architecture", "Arts", "Characters", "Design", "Food",
    "Natural Scenery", "Others", "Plants", "Products", "Science", "Transportation",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    prompts = []
    for category in CATEGORIES:
        source = args.source_dir / f"benchmark_{category}.json"
        rows = json.loads(source.read_text())
        if len(rows) != 1000 or any(row["category"] != category for row in rows):
            raise ValueError(f"{source} must contain 1,000 prompts from {category}")
        indices = list(range(len(rows)))
        random.Random(f"hpdv3-bench:20261010:{category}").shuffle(indices)
        prompts.extend(rows[index]["caption"] for index in sorted(indices[:100]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "subset.txt").write_text("\n".join(prompts) + "\n")
    for shard in range(8):
        part = prompts[150 * shard : 150 * (shard + 1)]
        (args.out_dir / f"shard_{shard}.txt").write_text("\n".join(part) + "\n")


if __name__ == "__main__":
    main()
