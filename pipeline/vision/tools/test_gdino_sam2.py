"""
Prototype GroundingDINO + SAM 2 pour localiser et détourer individuellement chaque
personnage Disney (même dans les scènes encadrées ou multi-personnages).

Sorties enregistrées dans pipeline/vision/data/debug_gdino_sam2/.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

VISION_DIR = Path(__file__).resolve().parent.parent
if str(VISION_DIR.parents[1]) not in sys.path:
    sys.path.insert(0, str(VISION_DIR.parents[1]))

from pipeline.core.archive import read_cbz_page_bytes
DEFAULT_REF_DIR = VISION_DIR / "data" / "references_characters"
DEFAULT_OUT_DIR = VISION_DIR / "data" / "debug_gdino_sam2"

DEFAULT_PROMPT = "cartoon duck. cartoon mouse. cartoon dog. cartoon character."


def load_gdino(model_id: str = "IDEA-Research/grounding-dino-tiny", device: str = "cpu"):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model


def load_sam2(sam_weights: str = "sam2_t.pt"):
    from ultralytics import SAM

    return SAM(sam_weights)


def _drop_enclosing_boxes(
    boxes: List[Tuple[int, int, int, int, float, str]],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int, float, str]]:
    """Supprime une grande boîte uniquement si c'est une boîte de scène (> 75 % de l'image englobant >= 2 boîtes).
    Si une boîte personnage englobe une sous-boîte partielle (tête, jambes...), on garde la grande boîte et on retire la sous-boîte."""
    if len(boxes) <= 1:
        return boxes
    img_area = max(1, img_w * img_h)
    by_area = sorted(range(len(boxes)), key=lambda idx: (boxes[idx][2] - boxes[idx][0]) * (boxes[idx][3] - boxes[idx][1]))
    keep = set(range(len(boxes)))
    for o_pos in range(len(by_area) - 1, -1, -1):
        idx_outer = by_area[o_pos]
        if idx_outer not in keep:
            continue
        ox1, oy1, ox2, oy2, osc, _ = boxes[idx_outer]
        o_area = max(1, (ox2 - ox1) * (oy2 - oy1))
        enclosed: List[int] = []
        for idx_inner in by_area[:o_pos]:
            if idx_inner not in keep:
                continue
            ix1, iy1, ix2, iy2, isc, _ = boxes[idx_inner]
            i_area = max(1, (ix2 - ix1) * (iy2 - iy1))
            inter_w = max(0, min(ix2, ox2) - max(ix1, ox1))
            inter_h = max(0, min(iy2, oy2) - max(iy1, oy1))
            if (inter_w * inter_h) / i_area >= 0.85 and o_area > i_area * 1.35:
                enclosed.append(idx_inner)
        if len(enclosed) >= 2 and (o_area / img_area) > 0.75:
            # Grande boîte de scène englobant plusieurs personnages : on la supprime
            if osc <= max(boxes[i][4] for i in enclosed) + 0.08:
                keep.discard(idx_outer)
        elif len(enclosed) == 1:
            # Sous-boîte partielle (tête, jambes...) dans la boîte complète du même personnage
            keep.discard(enclosed[0])
    return [boxes[i] for i in range(len(boxes)) if i in keep]


def _recover_attached_ink(rgb_arr: np.ndarray, mask: np.ndarray, radius: int = 14) -> np.ndarray:
    """Récupère les traits d'encre noire fins (cils, moustaches) directement rattachés au bord du masque SAM 2."""
    if mask.max() == 0:
        return mask
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    chroma = np.max(rgb_arr, axis=2).astype(np.int16) - np.min(rgb_arr, axis=2).astype(np.int16)
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    halo = (cv2.dilate(mask, k_halo, iterations=1) > 0) & (mask == 0)
    if not np.any(halo):
        return mask
    # Encre noire neutre uniquement (exclut les aplats sombres colorés comme un sapin vert ou sol rouge)
    bg_ref = float(np.percentile(gray[halo], 75))
    dark_ink = halo & (gray < 65) & (chroma < 45) & (gray < bg_ref - 60.0)
    if not np.any(dark_ink):
        return mask
    combined = ((mask > 0) | dark_ink).astype(np.uint8)
    num_lbl, lbl_map = cv2.connectedComponents(combined, connectivity=8)
    if num_lbl <= 1:
        return mask
    touching_lbls = np.unique(lbl_map[mask > 0])
    touching_lbls = touching_lbls[touching_lbls > 0]
    recovered_ink = np.isin(lbl_map, touching_lbls) & dark_ink
    if not np.any(recovered_ink):
        return mask
    ink_u8 = recovered_ink.astype(np.uint8) * 255
    ink_u8 = cv2.dilate(ink_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    return np.maximum(mask, ink_u8)


def _filter_boxes_with_dinov2(
    img: Image.Image,
    boxes: List[Tuple[int, int, int, int, float, str]],
    char_det,
    min_dino_score: float = 0.58,
) -> List[Tuple[int, int, int, int, float, str]]:
    """Écarte les faux positifs évidents (ballon, sac, cadre) dont la similarité max DINOv2 < min_dino_score."""
    if char_det is None or not boxes:
        return boxes
    crops = [img.crop((x1, y1, x2, y2)) for x1, y1, x2, y2, _, _ in boxes]
    tensors = torch.stack([char_det.transform(c) for c in crops]).to(char_det.device)
    with torch.inference_mode():
        embs = char_det.model(tensors).cpu().numpy()
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-8)
    sims_all = np.dot(embs, char_det.norm_embeddings.T)
    kept: List[Tuple[int, int, int, int, float, str]] = []
    for box, sims in zip(boxes, sims_all):
        if float(sims.max()) >= min_dino_score:
            kept.append(box)
    return kept


def detect_and_segment(
    img: Image.Image,
    processor,
    gdino_model,
    sam_model,
    prompt: str = DEFAULT_PROMPT,
    box_threshold: float = 0.24,
    text_threshold: float = 0.20,
    device: str = "cpu",
    run_sam: bool = True,
    max_dim: int = 1600,
    char_det=None,
    min_dino_score: float = 0.62,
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

    # Filtrer les boîtes géantes (> 92 % de l'image = cadre complet) et minuscules
    kept_boxes: List[Tuple[int, int, int, int, float, str]] = []
    for box, sc, lbl in zip(boxes, scores, labels):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 20:
            continue
        if bw * bh > 0.97 * (w * h):
            continue
        lbl_str = str(lbl).lower()
        # Le label générique "cartoon character" attire les sacs/objets : exiger un score plus strict
        if "character" in lbl_str and not any(k in lbl_str for k in ("duck", "mouse", "dog")) and float(sc) < 0.35:
            continue
        kept_boxes.append((x1, y1, x2, y2, float(sc), str(lbl)))

    if not kept_boxes:
        return rgb, []

    # NMS pour fusionner les boîtes redondantes sur un même personnage
    b_t = torch.tensor([[b[0], b[1], b[2], b[3]] for b in kept_boxes], dtype=torch.float32)
    s_t = torch.tensor([b[4] for b in kept_boxes], dtype=torch.float32)
    keep_idx = tv_ops.nms(b_t, s_t, iou_threshold=0.65).tolist()
    kept_boxes = [kept_boxes[idx] for idx in keep_idx]
    kept_boxes = _drop_enclosing_boxes(kept_boxes, w, h)
    if char_det is not None:
        kept_boxes = _filter_boxes_with_dinov2(work_rgb, kept_boxes, char_det, min_dino_score=min_dino_score)
        if not kept_boxes:
            return work_rgb, []

    # Légère marge (3 %, min 4 px ; 5 % en bas min 8 px) autour des boîtes pour ne pas couper pompons, pieds ou cils aux bords
    bboxes_xyxy = []
    pts_xy = []
    pts_lbl = []
    for bx1, by1, bx2, by2, _, _ in kept_boxes:
        pad_x = max(4, int((bx2 - bx1) * 0.03))
        pad_top = max(4, int((by2 - by1) * 0.03))
        pad_bottom = max(8, int((by2 - by1) * 0.05))
        px1 = max(0, bx1 - pad_x)
        py1 = max(0, by1 - pad_top)
        px2 = min(w, bx2 + pad_x)
        py2 = min(h, by2 + pad_bottom)
        bboxes_xyxy.append([px1, py1, px2, py2])
        # 1 point positif sur le corps (55 % hauteur) + 4 points négatifs aux coins de la marge
        cx = (bx1 + bx2) / 2.0
        cy = by1 + (by2 - by1) * 0.55
        pts_xy.append([
            [cx, cy],
            [float(px1 + 2), float(py1 + 2)],
            [float(px2 - 2), float(py1 + 2)],
            [float(px1 + 2), float(py2 - 2)],
            [float(px2 - 2), float(py2 - 2)],
        ])
        pts_lbl.append([1, 0, 0, 0, 0])
    if not run_sam or sam_model is None:
        scaled_boxes = [
            (int(b[0] / scale), int(b[1] / scale), int(b[2] / scale), int(b[3] / scale), b[4], b[5])
            for b in kept_boxes
        ]
        return work_rgb, scaled_boxes

    with torch.inference_mode():
        sam_res = sam_model.predict(
            work_rgb, bboxes=bboxes_xyxy, points=pts_xy, labels=pts_lbl, imgsz=768, verbose=False
        )
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for r in sam_res:
        if r.masks is not None:
            for m in r.masks.data.cpu().numpy():
                m_u8 = (cv2.resize(m.astype(np.float32), (w, h)) > 0.5).astype(np.uint8) * 255
                m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, close_k)
                # Garder la composante principale + îlots proches (<15 px) ou significatifs (>=15 %)
                num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
                if num_lbl > 1:
                    areas = stats[1:, cv2.CC_STAT_AREA]
                    main_idx = int(np.argmax(areas)) + 1
                    max_a = float(areas.max())
                    main_mask = (lbl_map == main_idx).astype(np.uint8)
                    near_main = cv2.dilate(main_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)), iterations=1) > 0
                    keep_lbls = [main_idx]
                    for idx, ar in enumerate(areas):
                        lbl_i = idx + 1
                        if lbl_i == main_idx or ar < max(35.0, max_a * 0.005):
                            continue
                        comp_mask = lbl_map == lbl_i
                        if ar >= max_a * 0.15 or np.any(comp_mask & near_main):
                            keep_lbls.append(lbl_i)
                    clean_m = np.isin(lbl_map, keep_lbls).astype(np.uint8) * 255
                    m_u8 = cv2.dilate(clean_m, dil_k, iterations=1)
                combined_mask = np.maximum(combined_mask, m_u8)

    scaled_boxes = [
        (int(b[0] / scale), int(b[1] / scale), int(b[2] / scale), int(b[3] / scale), b[4], b[5])
        for b in kept_boxes
    ]
    if combined_mask.max() == 0:
        return work_rgb, scaled_boxes

    orig_arr = np.array(work_rgb)
    combined_mask = _recover_attached_ink(orig_arr, combined_mask)
    isolated_arr = np.where(combined_mask[:, :, None] > 0, orig_arr, 255).astype(np.uint8)
    ys, xs = np.where(combined_mask > 0)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    isolated_img = Image.fromarray(isolated_arr).crop((cx1, cy1, cx2, cy2))
    return isolated_img, scaled_boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Test GroundingDINO + SAM 2 sur cas difficiles et échantillon")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--box-thresh", type=float, default=0.24)
    parser.add_argument("--text-thresh", type=float, default=0.20)
    parser.add_argument("--heroes", nargs="+", default=["DD", "MM", "US", "HDL", "FE", "GO", "DA", "PK"])
    parser.add_argument("--per-hero", type=int, default=2)
    parser.add_argument("--cbz", type=Path, default=None, help="Archive CBZ optionnelle dont tester la couverture")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Chargement GroundingDINO + SAM 2 ({device})...", flush=True)
    processor, gdino = load_gdino(device=device)
    sam2_path = VISION_DIR.parent / "models" / "sam2_t.pt"
    sam2 = load_sam2(str(sam2_path) if sam2_path.exists() else "sam2_t.pt")
    char_det = None
    char_idx = VISION_DIR.parent / "models" / "character_embeddings.npz"
    if char_idx.exists():
        from inducks_dbi.vision.vision import CoverCharacterDetector
        char_det = CoverCharacterDetector(char_idx, None)

    samples: List[Tuple[str, Image.Image]] = []
    fixed = [
        ("HDL_ARC_WDC_518", DEFAULT_REF_DIR / "HDL" / "ARC_WDC_518.jpg"),
        ("DA_2fa17c19c097", DEFAULT_REF_DIR / "DA" / "2fa17c19c097.jpg"),
        ("DD_ARC_BL_2", DEFAULT_REF_DIR / "DD" / "ARC_BL_2.jpg"),
        ("DD_ARC_BL_7", DEFAULT_REF_DIR / "DD" / "ARC_BL_7.jpg"),
        ("MM_ARC_MM__225", DEFAULT_REF_DIR / "MM" / "ARC_MM__225.jpg"),
    ]
    for name, p in fixed:
        if p.exists():
            samples.append((name, Image.open(p).convert("RGB")))

    seen_names = {n for n, _ in samples}
    for hero in args.heroes:
        hd = DEFAULT_REF_DIR / hero
        if not hd.exists():
            continue
        added = 0
        for p in sorted(hd.glob("*.jpg")):
            sname = f"{hero}_{p.stem}"
            if sname in seen_names:
                continue
            samples.append((sname, Image.open(p).convert("RGB")))
            seen_names.add(sname)
            added += 1
            if added >= args.per_hero:
                break

    if args.cbz:
        cover_bytes = read_cbz_page_bytes(args.cbz, 0)
        if cover_bytes:
            samples.append((f"{args.cbz.stem}_cover", Image.open(io.BytesIO(cover_bytes)).convert("RGB")))

    for name, orig in samples:
        isolated, boxes = detect_and_segment(
            orig, processor, gdino, sam2,
            box_threshold=args.box_thresh, text_threshold=args.text_thresh, device=device,
            char_det=char_det,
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
        out_p = args.out_dir / f"{name}_gdino_sam2.jpg"
        canvas.save(out_p, format="JPEG", quality=90)
        print(f"  [{name}] {len(boxes)} boîte(s) -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
