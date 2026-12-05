import argparse
import json
import re
from pathlib import Path
import shutil

try:
    from PIL import Image  # Required for default grid mode
except ImportError:
    Image = None

FILENAME_PATTERN_IMAGE_REWARD = re.compile(
    r"^(?P<prompt_num>\d{3})__prompt_seed:(?P<prompt_seed>\d+)__image_seed:(?P<image_num>\d+)\.png$"
)
FILENAME_PATTERN_PARTI = re.compile(
    r"(?P<prompt_num>\d+)__prompt_seed:(?P<prompt_seed>.+?)__image_seed:(?P<image_num>\d+)"
)
FILENAME_PATTERN_TOCA_SEEDED = re.compile(
    r"(?P<prompt_num>\d+)__image_seed:(?P<image_num>\d+)"
)

FILENAME_PATTERNS = {
    "image_reward": FILENAME_PATTERN_IMAGE_REWARD,
    "parti": FILENAME_PATTERN_PARTI,
    "toca": FILENAME_PATTERN_TOCA_SEEDED,
}


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Repack flat DPG-Bench images "
            "(000__prompt_seed:000__image_seed:000.png, ...) "
            "into one image per prompt, named by the original prompt filename "
            "using a mapping JSON.\n\n"
            "Default: expects exactly 4 samples per prompt and builds a 2x2 grid.\n"
            "Use --one-only to instead copy only the first sample per prompt."
        )
    )
    p.add_argument(
        "images_dir",
        type=Path,
        help="Dir with files like 000__prompt_seed:000__image_seed:000.png",
    )
    p.add_argument(
        "mapping_json",
        type=Path,
        help=(
            "Path to JSON mapping of the form "
            '{"0.txt": 0, "1.txt": 1, ..., "COCOval2014....txt": 299, ...}'
        ),
    )
    p.add_argument(
        "out_dir",
        type=Path,
        help="Output dir for final PNGs (pass this as $YOUR_IMAGE_PATH to DPG-Bench).",
    )
    p.add_argument(
        "--one-only",
        action="store_true",
        help="Use only the first sample per prompt (no grid; no requirement on #samples).",
    )
    p.add_argument(
        "--image-naming-mode",
        type=str,
        choices=FILENAME_PATTERNS.keys(),
        default="image_reward",
        help="Filename pattern to use for parsing prompt and image indices.",
    )
    return p.parse_args()


def collect_images(images_dir: Path, image_naming_pattern: re.Pattern):
    """
    Return a dict: prompt_num (int) -> list of (img_num (int), src_path (Path)).
    """
    mapping: dict[int, list[tuple[int, Path]]] = {}

    for entry in images_dir.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() != ".png":
            continue

        m = image_naming_pattern.match(entry.name)
        if not m:
            continue

        prompt_idx = int(m.group("prompt_num"))
        img_idx = int(m.group("image_num"))
        mapping.setdefault(prompt_idx, []).append((img_idx, entry))

    for k in mapping:
        mapping[k].sort(key=lambda x: x[0])

    return mapping


def load_reverse_mapping(mapping_json: Path):
    """
    Load mapping {filename.txt: index} and return reverse map {index: filename_stem}.
    """
    with mapping_json.open("r", encoding="utf-8") as f:
        forward = json.load(f)

    reverse: dict[int, str] = {}
    for fname, idx in forward.items():
        # idx is the line number / prompt_idx used in your merged text file
        if not isinstance(idx, int):
            raise ValueError(f"Mapping value for {fname!r} is not an int: {idx!r}")
        if not fname.endswith(".txt"):
            raise ValueError(f"Mapping key {fname!r} does not end with .txt")

        if idx in reverse and reverse[idx] != fname:
            raise ValueError(
                f"Duplicate index {idx} in mapping for {reverse[idx]!r} and {fname!r}"
            )
        reverse[idx] = Path(fname).stem  # e.g. "0", "COCOval2014...."

    if not reverse:
        raise ValueError(f"No entries found in mapping JSON: {mapping_json}")

    return reverse


def make_grid_image(paths, out_path: Path):
    """
    Build a 2x2 grid from 4 images in `paths` and save to `out_path`.
    """
    if Image is None:
        raise RuntimeError(
            "Pillow is required for grid mode but is not installed. "
            "Install with `pip install pillow`."
        )

    if len(paths) != 4:
        raise ValueError(f"Grid mode expects exactly 4 images, got {len(paths)}")

    imgs = [Image.open(p).convert("RGB") for p in paths]
    # Use the minimum width/height among selected images
    min_w = min(im.width for im in imgs)
    min_h = min(im.height for im in imgs)
    imgs = [im.resize((min_w, min_h)) for im in imgs]

    # Layout:
    # [0, 1]
    # [2, 3]
    grid_w = 2 * min_w
    grid_h = 2 * min_h
    grid = Image.new("RGB", (grid_w, grid_h), color=(0, 0, 0))

    for i, im in enumerate(imgs):
        row = i // 2
        col = i % 2
        x = col * min_w
        y = row * min_h
        grid.paste(im, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)


def main():
    args = parse_args()

    images_dir: Path = args.images_dir
    mapping_json: Path = args.mapping_json
    out_dir: Path = args.out_dir
    image_naming_pattern = FILENAME_PATTERNS[args.image_naming_mode]

    if not images_dir.is_dir():
        raise SystemExit(f"Images dir does not exist or is not a directory: {images_dir}")
    if not mapping_json.is_file():
        raise SystemExit(f"Mapping JSON not found: {mapping_json}")

    out_dir.mkdir(parents=True, exist_ok=True)

    img_mapping = collect_images(images_dir, image_naming_pattern)
    if not img_mapping:
        raise SystemExit(f"No matching PNG files found in {images_dir}")

    reverse_map = load_reverse_mapping(mapping_json)

    print(f"Found {len(img_mapping)} prompt index groups; mapping JSON has {len(reverse_map)} entries.")

    # In default mode, check global condition: all groups have exactly 4 images.
    if not args.one_only:
        bad = [
            (idx, len(imgs))
            for idx, imgs in img_mapping.items()
            if len(imgs) != 4
        ]
        if bad:
            msg_lines = [
                "Error: default mode expects exactly 4 images per prompt.",
                "The following prompt indices do not have 4 images:",
            ]
            for idx, count in bad:
                msg_lines.append(f"  prompt_idx={idx:03d}: {count} images")
            raise SystemExit("\n".join(msg_lines))

        if Image is None:
            raise SystemExit(
                "Pillow is required for default grid mode but is not installed.\n"
                "Install with `pip install pillow`, or rerun with --one-only."
            )

    for prompt_idx, imgs in sorted(img_mapping.items()):
        if prompt_idx not in reverse_map:
            print(
                f"Warning: prompt_idx {prompt_idx} has images but no corresponding "
                f"entry in mapping JSON; skipping."
            )
            continue

        base_name = reverse_map[prompt_idx]  # e.g., "0", "COCOval2014..."
        dest_path = out_dir / f"{base_name}.png"

        if args.one_only:
            # Use only the first sample
            _, src = imgs[0]
            print(f"[copy(one-only)] prompt_idx={prompt_idx} -> {base_name}.png from {src.name}")
            shutil.copy2(src, dest_path)
        else:
            # Expect exactly 4 samples, make grid
            src_paths = [p for _, p in imgs]  # already checked len == 4
            print(f"[grid] prompt_idx={prompt_idx} -> {base_name}.png from 4 images")
            make_grid_image(src_paths, dest_path)

    print(f"Done. Final DPG-Bench images are in: {out_dir}")
    print("You can now run: bash dpg_bench/dist_eval.sh <OUT_DIR> <RESOLUTION>")


if __name__ == "__main__":
    main()
