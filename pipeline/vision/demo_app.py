"""
Interface web interactive Gradio pour tester en direct les modèles de vision Disney :
- Détection de personnages par GroundingDINO + détourage SAM 2
- Identification Inducks (xapp) via DINOv2 (character_embeddings.npz)
- Prédiction dessinateur & origine (artist_embeddings.npz si présent)

Lancement :
  python pipeline/vision/demo_app.py
  python pipeline/vision/demo_app.py --share   # lien web partageable
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional

import gradio as gr
import torch
from PIL import Image, ImageDraw

VISION_DIR = Path(__file__).resolve().parent
MODELS_DIR = VISION_DIR.parent / "models"
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

os.environ.setdefault("DISNEY_VISION_MODELS_DIR", str(MODELS_DIR))

from test_gdino_sam2 import detect_and_segment, load_gdino, load_sam2  # noqa: E402

_STATE: dict = {}


def _get_models():
    if "gdino" not in _STATE:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        proc, gd = load_gdino(device=dev)
        sam_p = MODELS_DIR / "sam2_t.pt"
        sam = load_sam2(str(sam_p) if sam_p.exists() else "sam2_t.pt")
        _STATE["dev"] = dev
        _STATE["gdino"] = (proc, gd)
        _STATE["sam"] = sam

    if "char_det" not in _STATE:
        idx_p = MODELS_DIR / "character_embeddings.npz"
        if idx_p.exists():
            from inducks_dbi.vision import CoverCharacterDetector
            _STATE["char_det"] = CoverCharacterDetector(idx_p, None)
        else:
            _STATE["char_det"] = None
    return _STATE


def _load_image_from_input(uploaded_file, page_num: int) -> Optional[Image.Image]:
    if uploaded_file is None:
        return None
    f_path = Path(uploaded_file.name if hasattr(uploaded_file, "name") else str(uploaded_file))
    suf = f_path.suffix.lower()
    if suf == ".cbz":
        with zipfile.ZipFile(f_path, "r") as zf:
            imgs = sorted(n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
            idx = max(0, min(len(imgs) - 1, int(page_num) - 1))
            if imgs:
                return Image.open(io.BytesIO(zf.read(imgs[idx]))).convert("RGB")
        return None
    if suf in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        return Image.open(f_path).convert("RGB")
    return None


def _match_crops_batch(char_det, crops: list[Image.Image], min_score: float) -> list[list[tuple[str, float]]]:
    """Encode tous les crops en un seul batch DINOv2 et classe par moyenne top-3 par personnage
    (évite que DD écrase HDL par simple volume d'exemples dans l'index)."""
    if char_det is None or not crops:
        return [[] for _ in crops]
    from inducks_dbi.vision import MAJOR_DISNEY_CHARACTERS

    tensors = torch.stack([char_det.transform(c) for c in crops]).to(char_det.device)
    with torch.inference_mode():
        embs = char_det.model(tensors).cpu().numpy()
    np = char_det.np
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-8)
    sims_all = np.dot(embs, char_det.norm_embeddings.T)

    out: list[list[tuple[str, float]]] = []
    for sims in sims_all:
        # Regrouper les 50 meilleurs voisins par personnage et scorer par moyenne des 3 meilleurs
        top_indices = np.argsort(sims)[::-1][:50]
        by_hero: dict[str, list[float]] = {}
        for idx in top_indices:
            sim = float(sims[idx])
            if sim < min_score:
                continue
            code = str(char_det.metadata[idx].get("hero", "")).strip()
            if not code or code == "--":
                continue
            by_hero.setdefault(code, []).append(sim)

        scored: dict[str, float] = {}
        for code, vals in by_hero.items():
            if code in MAJOR_DISNEY_CHARACTERS and (len(vals) >= 2 or vals[0] >= max(min_score + 0.05, 0.77)):
                top3 = sorted(vals, reverse=True)[:3]
                scored[code] = sum(top3) / len(top3)
            elif len(vals) >= 3 and vals[0] >= max(min_score + 0.06, 0.78):
                top3 = sorted(vals, reverse=True)[:3]
                scored[code] = sum(top3) / len(top3)

        if not scored:
            out.append([])
            continue
        ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
        best_sc = ranked[0][1]
        # Garder le meilleur + les co-candidats majeurs très proches (<= 0.025 d'écart)
        kept = [
            (c, sc) for c, sc in ranked[:3]
            if c == ranked[0][0] or (c in MAJOR_DISNEY_CHARACTERS and (best_sc - sc) <= 0.025)
        ]
        out.append(kept)
    return out


def analyze_image(
    uploaded_file,
    page_num: int,
    box_threshold: float,
    min_score: float,
    use_sam2: bool,
):
    pil_img = _load_image_from_input(uploaded_file, page_num)
    if pil_img is None:
        return None, None, "Dépose une image (`.jpg`, `.png`, `.webp`) ou une archive `.cbz`."

    t0 = time.perf_counter()
    st = _get_models()
    proc, gd = st["gdino"]
    sam = st["sam"]
    dev = st["dev"]
    char_det = st["char_det"]

    isolated_img, boxes = detect_and_segment(
        pil_img, proc, gd, sam,
        box_threshold=box_threshold, device=dev, run_sam=use_sam2,
        char_det=char_det, min_dino_score=min(0.58, min_score),
    )

    annotated = pil_img.copy()
    draw = ImageDraw.Draw(annotated)
    crops = [pil_img.crop((x1, y1, x2, y2)) for x1, y1, x2, y2, _, _ in boxes]
    matches = _match_crops_batch(char_det, crops, min_score=min_score)

    found_xapp: dict[str, float] = {}
    box_lines: list[str] = []
    for i, ((x1, y1, x2, y2, g_sc, g_lbl), cands) in enumerate(zip(boxes, matches), 1):
        hero_str = cands[0][0] if cands else "?"
        d_sc = cands[0][1] if cands else 0.0
        for hc, hsc in cands:
            found_xapp[hc] = max(found_xapp.get(hc, 0.0), hsc)
        draw.rectangle((x1, y1, x2, y2), outline=(220, 30, 30), width=3)
        cands_txt = ", ".join(f"{c}({s:.2f})" for c, s in cands) if cands else f"{g_lbl} ({g_sc:.2f})"
        draw.text((x1 + 4, max(2, y1 - 14)), cands_txt, fill=(220, 30, 30))
        box_lines.append(f"- Boîte {i} `({x1},{y1},{x2},{y2})` : **{cands_txt}** (GDINO={g_sc:.2f})")

    from inducks_dbi.vision import detect_cover_artist
    art_res = detect_cover_artist(pil_img)

    dt = time.perf_counter() - t0
    xapp_sorted = sorted(found_xapp.keys(), key=lambda c: found_xapp[c], reverse=True)
    summary = [
        f"### Temps : `{dt:.2f} s` | Personnages (`xapp`) : **`{', '.join(xapp_sorted) or 'aucun'}`**",
        "",
        *box_lines,
    ]
    if art_res.get("artists") or art_res.get("origins"):
        summary.append("")
        summary.append(f"**Style dessinateur** : `{art_res.get('artists', [])}` | **Origines** : `{art_res.get('origins', [])}`")
    elif not (MODELS_DIR / "artist_embeddings.npz").exists():
        summary.append("")
        summary.append("*(Index `artist_embeddings.npz` non encore généré.)*")

    return annotated, isolated_img, "\n".join(summary)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Disney Comics Vision — Démo") as demo:
        gr.Markdown("# Disney Comics Vision\nTestez en direct **GroundingDINO + SAM 2 + DINOv2** sur n'importe quelle couverture ou illustration.")
        with gr.Row():
            with gr.Column(scale=1):
                in_file = gr.File(
                    label="Image ou archive CBZ",
                    file_types=[".jpg", ".jpeg", ".png", ".webp", ".bmp", ".cbz"],
                )
                in_page = gr.Number(value=1, precision=0, minimum=1, label="Page si CBZ (1 = couverture)")
                in_bt = gr.Slider(0.15, 0.50, value=0.28, step=0.01, label="Seuil GroundingDINO (box_threshold)")
                in_ms = gr.Slider(0.40, 0.85, value=0.60, step=0.01, label="Seuil DINOv2 (min_score)")
                in_sam = gr.Checkbox(value=True, label="Détourage SAM 2 (décocher pour 2x plus rapide)")
                btn = gr.Button("Analyser", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    out_boxes = gr.Image(type="pil", label="Boîtes & Personnages identifiés")
                    out_iso = gr.Image(type="pil", label="Détourage SAM 2")
                out_md = gr.Markdown()

        btn.click(
            fn=analyze_image,
            inputs=[in_file, in_page, in_bt, in_ms, in_sam],
            outputs=[out_boxes, out_iso, out_md],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Démo web Gradio Disney Comics Vision")
    parser.add_argument("--share", action="store_true", help="Créer une URL publique Gradio temporaire")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    _get_models()  # Préchargement avant ouverture de l'UI pour éviter l'attente au 1er clic
    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
