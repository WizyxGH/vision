"""
pipeline.ocr.engine — Moteur d'OCR PaddleOCR (PP-OCRv6) centralisé.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from inducks_dbi.pipeline.paddle_runtime import prepare_paddle_runtime

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_use_mkldnn", "0")

try:
    prepare_paddle_runtime()
    import paddle
    from paddleocr import PaddleOCR
    HAS_PADDLE = True
except Exception:
    paddle = None
    HAS_PADDLE = False
    PaddleOCR = None

_OCR_INSTANCES: Dict[tuple, Any] = {}
DEFAULT_OCR_VERSION = os.environ.get("PADDLE_OCR_VERSION", "PP-OCRv6")


def get_ocr_engine(
    lang: str = "it",
    ocr_version: Optional[str] = DEFAULT_OCR_VERSION,
    use_textline_orientation: bool = False,
    device: Optional[str] = None,
    rec_batch_num: Optional[int] = None,
    text_detection_model_name: Optional[str] = None,
    text_recognition_model_name: Optional[str] = None,
) -> Any:
    """Retourne une instance singleton de PaddleOCR pour la configuration demandée."""
    if not HAS_PADDLE or PaddleOCR is None:
        return None
    # "latin" est un nom de groupe de modèles, pas un code langue reconnu par PP-OCRv6/v5
    effective_lang = "it" if lang == "latin" else lang
    key = (
        effective_lang,
        ocr_version,
        use_textline_orientation,
        device,
        rec_batch_num,
        text_detection_model_name,
        text_recognition_model_name,
    )
    if key not in _OCR_INSTANCES:
        if hasattr(PaddleOCR, "predict"):
            cfg: Dict[str, Any] = {
                "enable_mkldnn": False,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": use_textline_orientation,
            }
            if text_detection_model_name:
                cfg["text_detection_model_name"] = text_detection_model_name
            if text_recognition_model_name:
                cfg["text_recognition_model_name"] = text_recognition_model_name
            if not (text_detection_model_name and text_recognition_model_name):
                cfg["lang"] = effective_lang
                if ocr_version is not None:
                    cfg["ocr_version"] = ocr_version
            if device:
                cfg["device"] = device
            if rec_batch_num is not None:
                cfg["text_recognition_batch_size"] = rec_batch_num
            _OCR_INSTANCES[key] = PaddleOCR(**cfg)
        else:
            use_gpu = device == "gpu"
            if paddle is not None:
                try:
                    paddle.device.set_device("gpu" if use_gpu else "cpu")
                except Exception:
                    use_gpu = False
            kwargs: Dict[str, Any] = {
                "use_angle_cls": use_textline_orientation,
                "lang": lang,
                "show_log": False,
                "enable_mkldnn": False,
            }
            if use_gpu:
                kwargs["use_gpu"] = True
            if rec_batch_num is not None:
                kwargs["rec_batch_num"] = rec_batch_num
            _OCR_INSTANCES[key] = PaddleOCR(**kwargs)
    return _OCR_INSTANCES[key]


def _make_line(poly_pts: Any, text: str, conf: float, inv_scale: float) -> Optional[Dict[str, Any]]:
    txt = str(text or "").strip()
    if not txt:
        return None
    poly = [[float(pt[0]) * inv_scale, float(pt[1]) * inv_scale] for pt in poly_pts]
    xs = [pt[0] for pt in poly]
    ys = [pt[1] for pt in poly]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return {
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
        "text": txt,
        "confidence": float(conf),
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "poly": poly,
    }


def run_ocr_on_image(engine: Any, image_input: Any, inv_scale: float = 1.0) -> List[Dict[str, Any]]:
    """Exécute `engine` (PaddleOCR 3.x ou 2.x) sur un chemin ou ndarray et normalise les lignes."""
    if engine is None:
        return []
    target = str(image_input) if isinstance(image_input, Path) else image_input
    lines: List[Dict[str, Any]] = []

    if hasattr(engine, "predict"):
        for r in engine.predict(target) or []:
            texts = r.get("rec_texts") or []
            scores = r.get("rec_scores") or []
            polys = r.get("dt_polys")
            if polys is None:
                polys = r.get("rec_polys")
            if polys is None:
                continue
            for i, raw in enumerate(texts):
                if i >= len(polys):
                    continue
                conf = float(scores[i]) if i < len(scores) else 0.0
                item = _make_line(polys[i], raw, conf, inv_scale)
                if item is not None:
                    lines.append(item)
        return lines

    raw_res = engine.ocr(target, cls=False)
    box_list = raw_res[0] if raw_res and len(raw_res) > 0 and raw_res[0] else []
    for entry in box_list:
        if not entry or len(entry) < 2:
            continue
        poly_pts, (txt, conf) = entry
        item = _make_line(poly_pts, txt, conf, inv_scale)
        if item is not None:
            lines.append(item)
    return lines


def ocr_page_image(image_path: Path, lang: str = "it") -> List[Dict[str, Any]]:
    """Exécute PaddleOCR sur une image et retourne les lignes détectées normalisées."""
    engine = get_ocr_engine(lang)
    if not engine:
        return []
    try:
        return run_ocr_on_image(engine, image_path)
    except Exception as e:
        print(f"[ocr.engine] Erreur OCR sur {image_path}: {e}")
        return []
