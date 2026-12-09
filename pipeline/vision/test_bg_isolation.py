"""
Prototype isolé de détourage / isolation du personnage principal sur un petit échantillon
d'images (avant toute application sur l'ensemble du dataset).

Utilise rembg s'il est installé, sinon OpenCV GrabCut centré + détection de contours.
Enregistre les résultats (image isolée + crop englobant + comparaison côte à côte) dans
pipeline/vision/data/debug_isolated/ pour inspection visuelle.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

VISION_DIR = Path(__file__).resolve().parent
DEFAULT_REF_DIR = VISION_DIR / "data" / "references_characters"
DEFAULT_DEBUG_DIR = VISION_DIR / "data" / "debug_isolated"


_REMBG_SESSIONS: dict = {}


def isolate_subject_rembg(
    img: Image.Image,
    pad: int = 8,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    from rembg import new_session, remove

    orig_rgb = img.convert("RGB")
    orig_rgba = orig_rgb.convert("RGBA")

    def _alpha(model_name: str) -> np.ndarray:
        sess = _REMBG_SESSIONS.get(model_name)
        if sess is None:
            sess = new_session(model_name)
            _REMBG_SESSIONS[model_name] = sess
        return np.array(remove(orig_rgba, session=sess))[:, :, 3]

    a_anime = _alpha("isnet-anime")
    a_gen = _alpha("isnet-general-use")
    # isnet-anime cible le personnage dessiné ; isnet-general-use ne complète que les zones
    # très sûres (>= 200, ex. oreilles/pieds sombres) sans ramener le décor de fond.
    fg_mask = np.where((a_anime >= 45) | (a_gen >= 200), 255, 0).astype(np.uint8)

    # Ne garder que les composantes principales (>= 12 % de la plus grande) et remplir leurs trous internes
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        areas = [cv2.contourArea(c) for c in contours]
        max_area = max(areas) if areas else 0.0
        clean_mask = np.zeros_like(fg_mask)
        kept = [c for c, ar in zip(contours, areas) if ar >= max(150.0, max_area * 0.12)]
        if kept:
            cv2.drawContours(clean_mask, kept, -1, 255, thickness=cv2.FILLED)
            fg_mask = clean_mask

    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.dilate(fg_mask, dil_kernel, iterations=1)

    ys, xs = np.where(fg_mask > 0)
    h, w = fg_mask.shape
    if len(xs) == 0 or len(ys) == 0:
        return orig_rgb, (0, 0, w, h)
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    y2 = min(h, int(ys.max()) + 1 + pad)

    orig_arr = np.array(orig_rgb)
    out_arr = np.where(fg_mask[:, :, None] > 0, orig_arr, 255).astype(np.uint8)
    return Image.fromarray(out_arr).crop((x1, y1, x2, y2)), (x1, y1, x2, y2)


def isolate_subject_grabcut(img: Image.Image) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    # Initialiser le rectangle central (marge 8 % sur les côtés, 10 % haut/bas)
    rect = (max(1, int(w * 0.08)), max(1, int(h * 0.10)), max(10, int(w * 0.84)), max(10, int(h * 0.80)))
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return img.convert("RGB"), (0, 0, w, h)

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype("uint8")
    ys, xs = np.where(fg_mask > 0)
    if len(xs) < (w * h * 0.03):
        return img.convert("RGB"), (0, 0, w, h)

    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    out = np.where(fg_mask[:, :, None] == 1, rgb, 255).astype("uint8")
    cropped = Image.fromarray(out).crop((x1, y1, x2, y2))
    return cropped, (x1, y1, x2, y2)


def isolate_subject(img: Image.Image) -> Tuple[Image.Image, Tuple[int, int, int, int], str]:
    try:
        import rembg  # noqa: F401
        isolated, box = isolate_subject_rembg(img)
        return isolated, box, "rembg"
    except ImportError:
        isolated, box = isolate_subject_grabcut(img)
        return isolated, box, "grabcut"


def main() -> None:
    parser = argparse.ArgumentParser(description="Test isolé de détourage sur échantillon d'images")
    parser.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DEBUG_DIR)
    parser.add_argument("--heroes", nargs="+", default=["DD", "MM", "US", "HDL", "FE", "GO", "DA", "PK"])
    parser.add_argument("--per-hero", type=int, default=4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples: List[Tuple[str, Path]] = []
    for hero in args.heroes:
        hd = args.ref_dir / hero
        if not hd.exists():
            continue
        for p in sorted(hd.glob("*.jpg"))[: args.per_hero]:
            samples.append((hero, p))

    if not samples:
        print(f"Aucune image trouvée dans {args.ref_dir}")
        return

    for hero, img_path in samples:
        orig = Image.open(img_path).convert("RGB")
        isolated, box, method = isolate_subject(orig)
        boxed = orig.copy()
        ImageDraw.Draw(boxed).rectangle(box, outline=(255, 0, 0), width=3)

        # Assembler [Original + Boîte | Détouré]
        h_max = max(boxed.height, isolated.height)
        canvas = Image.new("RGB", (boxed.width + isolated.width + 10, h_max), (240, 240, 240))
        canvas.paste(boxed, (0, 0))
        canvas.paste(isolated, (boxed.width + 10, 0))
        out_path = args.out_dir / f"{hero}_{img_path.stem}_{method}.jpg"
        canvas.save(out_path, format="JPEG", quality=90)
        print(f"  [{method}] {hero}/{img_path.name} -> {out_path.name} (box={box})")


if __name__ == "__main__":
    main()
