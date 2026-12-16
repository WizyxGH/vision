"""
Prépare un dataset YOLO (classe unique `character`) à partir de `references_characters/`
en pré-annotant automatiquement les boîtes via GroundingDINO + filtre DINOv2.

Sortie par défaut : `pipeline/vision/data/yolo_characters/`
- `images/{train,val}/`
- `labels/{train,val}/` (format YOLO : `0 cx cy w h`)
- `data.yaml` et `classes.txt`
- `preview/` (aperçus avec boîtes rouges pour contrôle visuel rapide)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image, ImageDraw

from inducks_dbi.vision.vision import CoverCharacterDetector
from pipeline.vision.tools.test_gdino_sam2 import (
    DEFAULT_REF_DIR,
    VISION_DIR,
    detect_and_segment,
    load_gdino,
)

DEFAULT_YOLO_DIR = VISION_DIR / "data" / "yolo_characters"


def _open_rgb_safe(path: Path) -> Image.Image:
    with Image.open(path) as im:
        if im.mode == "P":
            return im.convert("RGBA").convert("RGB")
        return im.convert("RGB")


def _collect_samples(ref_dir: Path, heroes: List[str], target: int, seed: int) -> List[Tuple[str, Path]]:
    rng = random.Random(seed)
    per_hero_pools: List[Tuple[str, List[Path]]] = []
    for hero in heroes:
        hd = ref_dir / hero
        if not hd.is_dir():
            continue
        files = sorted(p for p in hd.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if files:
            rng.shuffle(files)
            per_hero_pools.append((hero, files))

    selected: List[Tuple[str, Path]] = []
    idx = 0
    while len(selected) < target and per_hero_pools:
        next_pools = []
        for hero, files in per_hero_pools:
            if idx < len(files) and len(selected) < target:
                selected.append((hero, files[idx]))
            if idx + 1 < len(files):
                next_pools.append((hero, files))
        per_hero_pools = next_pools
        idx += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Pré-annotation YOLO sur references_characters")
    parser.add_argument("--target", type=int, default=250)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_YOLO_DIR)
    parser.add_argument("--heroes", nargs="+", default=None)
    parser.add_argument("--box-thresh", type=float, default=0.24)
    parser.add_argument("--text-thresh", type=float, default=0.20)
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Chargement GroundingDINO + DINOv2 ({device})...", flush=True)
    processor, gdino = load_gdino(device=device)
    char_idx = VISION_DIR.parent / "models" / "character_embeddings.npz"
    char_det = CoverCharacterDetector(char_idx, None) if char_idx.exists() else None

    heroes = args.heroes or ([d.name for d in sorted(DEFAULT_REF_DIR.iterdir()) if d.is_dir()] if DEFAULT_REF_DIR.is_dir() else [])
    samples = _collect_samples(DEFAULT_REF_DIR, heroes, args.target, args.seed)
    print(f"Échantillon sélectionné : {len(samples)} images", flush=True)

    for split in ("train", "val"):
        (args.out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir = args.out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    rng.shuffle(samples)

    kept_total = 0
    boxes_total = 0
    skipped_empty = 0

    for i, (hero, img_path) in enumerate(samples, start=1):
        try:
            orig = _open_rgb_safe(img_path)
        except Exception as exc:
            print(f"  [SKIP] {img_path.name}: {exc}", flush=True)
            continue

        _, boxes = detect_and_segment(
            orig,
            processor,
            gdino,
            sam_model=None,
            box_threshold=args.box_thresh,
            text_threshold=args.text_thresh,
            max_dim=640,
            device=device,
            char_det=char_det,
            run_sam=False,
        )
        if not boxes:
            skipped_empty += 1
            continue

        w, h = orig.size
        yolo_lines: List[str] = []
        vis = orig.copy()
        draw = ImageDraw.Draw(vis)
        for x1, y1, x2, y2, sc, lbl in boxes:
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            cx = (x1 + x2) / (2.0 * w)
            cy = (y1 + y2) / (2.0 * h)
            nw = bw / float(w)
            nh = bh / float(h)
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=2)
            draw.text((x1 + 3, max(0, y1 - 12)), f"{sc:.2f}", fill=(255, 0, 0))

        split = "val" if (kept_total % max(1, int(round(1.0 / args.val_ratio)))) == 0 else "train"
        stem = f"{hero}_{img_path.stem}"
        orig.save(args.out_dir / "images" / split / f"{stem}.jpg", format="JPEG", quality=95)
        (args.out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        if kept_total < 40:
            vis.save(preview_dir / f"{split}_{stem}.jpg", format="JPEG", quality=88)

        kept_total += 1
        boxes_total += len(yolo_lines)
        if i % 10 == 0 or i == len(samples):
            print(f"  Progression : {i}/{len(samples)} (conservées: {kept_total}, boîtes: {boxes_total}, vides: {skipped_empty})", flush=True)

    (args.out_dir / "classes.txt").write_text("character\n", encoding="utf-8")
    data_yaml = (
        f"path: {args.out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['character']\n"
    )
    (args.out_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print(f"Terminé : {kept_total} images, {boxes_total} boîtes -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
