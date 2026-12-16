"""
Test de détourage haute précision avec GroundingDINO + BiRefNet (alpha matting 1024x1024).

Compare la qualité des bords fins (cils, pompons, trous internes) sans rustines OpenCV
sur les cas difficiles dans pipeline/vision/data/debug_birefnet/.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.core.archive import read_cbz_page_bytes

from test_gdino_sam2 import (
    DEFAULT_PROMPT,
    DEFAULT_REF_DIR,
    VISION_DIR,
    _filter_boxes_with_dinov2,
    load_gdino,
)

DEFAULT_OUT_DIR = VISION_DIR / "data" / "debug_birefnet"

_BIREFNET_TF = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_birefnet(model_id: str = "ZhengPeng7/BiRefNet", device: str = "cpu"):
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(model_id, trust_remote_code=True)
    model.to(device)
    model.eval()
    return model


def _run_birefnet_alpha(crop_rgb: Image.Image, birefnet_model, device: str = "cpu") -> np.ndarray:
    """Retourne une carte alpha float32 [0, 1] à la taille exacte de crop_rgb."""
    inp = _BIREFNET_TF(crop_rgb).unsqueeze(0).to(device)
    with torch.inference_mode():
        preds = birefnet_model(inp)[-1].sigmoid().cpu()[0, 0].numpy()
    alpha_img = Image.fromarray((np.clip(preds, 0.0, 1.0) * 255.0).astype(np.uint8))
    alpha_resized = alpha_img.resize(crop_rgb.size, Image.Resampling.BILINEAR)
    return np.asarray(alpha_resized, dtype=np.float32) / 255.0


def _drop_scene_boxes(
    boxes: List[Tuple[int, int, int, int, float, str]],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int, float, str]]:
    """Ne supprime une boîte englobante que si c'est une vraie boîte de scène (> 75 % de l'image englobant >= 2 boîtes)."""
    if len(boxes) <= 1:
        return boxes
    img_area = max(1, img_w * img_h)
    by_area = sorted(range(len(boxes)), key=lambda i: (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
    keep = set(range(len(boxes)))
    for o_pos in range(len(by_area) - 1, -1, -1):
        idx_outer = by_area[o_pos]
        if idx_outer not in keep:
            continue
        ox1, oy1, ox2, oy2, osc, _ = boxes[idx_outer]
        o_area = max(1, (ox2 - ox1) * (oy2 - oy1))
        enclosed = []
        for idx_inner in by_area[:o_pos]:
            if idx_inner not in keep:
                continue
            ix1, iy1, ix2, iy2, _, _ = boxes[idx_inner]
            i_area = max(1, (ix2 - ix1) * (iy2 - iy1))
            inter = max(0, min(ix2, ox2) - max(ix1, ox1)) * max(0, min(iy2, oy2) - max(iy1, oy1))
            if inter / i_area >= 0.85 and o_area > i_area * 1.35:
                enclosed.append(idx_inner)
        if len(enclosed) >= 2 and (o_area / img_area) > 0.75:
            keep.discard(idx_outer)
        elif len(enclosed) == 1:
            keep.discard(enclosed[0])
    return [boxes[i] for i in range(len(boxes)) if i in keep]


def detect_and_matte(
    img: Image.Image,
    processor,
    gdino_model,
    birefnet_model,
    prompt: str = DEFAULT_PROMPT,
    box_threshold: float = 0.24,
    text_threshold: float = 0.20,
    device: str = "cpu",
    max_dim: int = 1600,
    char_det=None,
    min_dino_score: float = 0.58,
) -> Tuple[Image.Image, List[Tuple[int, int, int, int, float, str]]]:
    import torchvision.ops as tv_ops

    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = 1.0
    if max(orig_w, orig_h) > max_dim:
        scale = max_dim / float(max(orig_w, orig_h))
        work_rgb = rgb.resize((int(orig_w * scale), int(orig_h * scale)), Image.Resampling.BILINEAR)
    else:
        work_rgb = rgb
    w, h = work_rgb.size

    inputs = processor(images=work_rgb, text=prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = gdino_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(h, w)],
    )[0]

    boxes = results["boxes"].cpu().numpy()
    scores = results["scores"].cpu().numpy()
    labels = results.get("text_labels") or results.get("labels", [])

    kept_boxes: List[Tuple[int, int, int, int, float, str]] = []
    for box, sc, lbl in zip(boxes, scores, labels):
        x1, y1, x2, y2 = [max(0, min(w if i % 2 == 0 else h, int(round(v)))) for i, v in enumerate(box)]
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            continue
        if (x2 - x1) * (y2 - y1) > 0.97 * (w * h):
            continue
        kept_boxes.append((x1, y1, x2, y2, float(sc), str(lbl)))

    if kept_boxes:
        b_t = torch.tensor([[b[0], b[1], b[2], b[3]] for b in kept_boxes], dtype=torch.float32)
        s_t = torch.tensor([b[4] for b in kept_boxes], dtype=torch.float32)
        keep_idx = tv_ops.nms(b_t, s_t, iou_threshold=0.65).tolist()
        kept_boxes = [kept_boxes[i] for i in keep_idx]
        kept_boxes = _drop_scene_boxes(kept_boxes, w, h)
        if char_det is not None:
            kept_boxes = _filter_boxes_with_dinov2(work_rgb, kept_boxes, char_det, min_dino_score=min_dino_score)

    combined_alpha = np.zeros((h, w), dtype=np.float32)
    if not kept_boxes:
        # Fallback plein cadre (ex. gros plan portrait US_7b990367ed29)
        combined_alpha = _run_birefnet_alpha(work_rgb, birefnet_model, device=device)
    else:
        for bx1, by1, bx2, by2, _, _ in kept_boxes:
            pad_x = max(12, int((bx2 - bx1) * 0.08))
            pad_y = max(12, int((by2 - by1) * 0.08))
            px1, py1 = max(0, bx1 - pad_x), max(0, by1 - pad_y)
            px2, py2 = min(w, bx2 + pad_x), min(h, by2 + pad_y)
            crop = work_rgb.crop((px1, py1, px2, py2))
            alpha_crop = _run_birefnet_alpha(crop, birefnet_model, device=device)
            combined_alpha[py1:py2, px1:px2] = np.maximum(combined_alpha[py1:py2, px1:px2], alpha_crop)

    scaled_boxes = [
        (int(b[0] / scale), int(b[1] / scale), int(b[2] / scale), int(b[3] / scale), b[4], b[5])
        for b in kept_boxes
    ]
    ys, xs = np.where(combined_alpha > 0.15)
    if len(xs) == 0:
        return work_rgb, scaled_boxes

    orig_arr = np.asarray(work_rgb, dtype=np.float32)
    a3 = combined_alpha[:, :, None]
    isolated_arr = np.clip(orig_arr * a3 + 255.0 * (1.0 - a3), 0, 255).astype(np.uint8)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    isolated_img = Image.fromarray(isolated_arr).crop((cx1, cy1, cx2, cy2))
    return isolated_img, scaled_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Test GroundingDINO + BiRefNet sur cas difficiles")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-id", type=str, default="ZhengPeng7/BiRefNet")
    parser.add_argument("--cbz", type=Path, default=None, help="Archive CBZ optionnelle dont tester la couverture")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Chargement GroundingDINO + {args.model_id} ({device})...", flush=True)
    processor, gdino = load_gdino(device=device)
    birefnet = load_birefnet(args.model_id, device=device)

    char_det = None
    char_idx = VISION_DIR.parent / "models" / "character_embeddings.npz"
    if char_idx.exists():
        from inducks_dbi.vision.vision import CoverCharacterDetector
        char_det = CoverCharacterDetector(char_idx, None)

    samples: List[Tuple[str, Image.Image]] = []
    targets = [
        ("DA_08c3a4e79ef5", DEFAULT_REF_DIR / "DA" / "08c3a4e79ef5.jpg"),
        ("DD_ARC_BL_2", DEFAULT_REF_DIR / "DD" / "ARC_BL_2.jpg"),
        ("DD_ARC_BL_7", DEFAULT_REF_DIR / "DD" / "ARC_BL_7.jpg"),
        ("DD_1ad5122df2e2", DEFAULT_REF_DIR / "DD" / "1ad5122df2e2.jpg"),
        ("HDL_ARC_WDC_518", DEFAULT_REF_DIR / "HDL" / "ARC_WDC_518.jpg"),
        ("HDL_63edf38308e9", DEFAULT_REF_DIR / "HDL" / "63edf38308e9.jpg"),
        ("FE_7504e64fb03e", DEFAULT_REF_DIR / "FE" / "7504e64fb03e.jpg"),
        ("MM_694d30d06f91", DEFAULT_REF_DIR / "MM" / "694d30d06f91.jpg"),
        ("US_7b990367ed29", DEFAULT_REF_DIR / "US" / "7b990367ed29.jpg"),
    ]
    for name, p in targets:
        if p.exists():
            samples.append((name, Image.open(p).convert("RGB")))

    if args.cbz:
        cover_bytes = read_cbz_page_bytes(args.cbz, 0)
        if cover_bytes:
            samples.append((f"{args.cbz.stem}_cover", Image.open(io.BytesIO(cover_bytes)).convert("RGB")))

    for name, orig in samples:
        isolated, boxes = detect_and_matte(
            orig, processor, gdino, birefnet, device=device, char_det=char_det,
        )
        vis = orig.copy()
        draw = ImageDraw.Draw(vis)
        for x1, y1, x2, y2, sc, lbl in boxes:
            draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
            draw.text((x1 + 4, max(0, y1 - 14)), f"{lbl} {sc:.2f}", fill=(255, 0, 0))
        h_max = max(vis.height, isolated.height)
        canvas = Image.new("RGB", (vis.width + isolated.width + 10, h_max), (240, 240, 240))
        canvas.paste(vis, (0, 0))
        canvas.paste(isolated, (vis.width + 10, 0))
        out_p = args.out_dir / f"{name}_birefnet.jpg"
        canvas.save(out_p, format="JPEG", quality=90)
        print(f"  [{name}] {len(boxes)} boîte(s) -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
