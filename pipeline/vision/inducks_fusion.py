"""
Moteur de Fusion Multi-Modale pour l'indexation des personnages Disney selon la norme Bolderbast.
Combine :
1. L'OCR textuel du titre (Title Hero imprimé / logo).
2. La détection visuelle de la tête/macaron dans le bandeau supérieur de la page 1.
3. La segmentation des cases et reconnaissance visuelle multi-échelles (DINOv2).
4. L'OCR des dialogues dans les bulles.
5. La cohérence du graphe d'univers Inducks (Ducks vs Mice vs Forest).
6. Les règles strictes de formatage Bolderbast (hero et [xapp:...]).
"""

import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from PIL import Image

try:
    from pipeline.config import DATA_DIR
    from pipeline.vision.characters import DEFAULT_INDEX_PATH, PageCharacterDetector
except ImportError:
    DATA_DIR = Path(__file__).resolve().parents[2] / "data"
    from page_character_detector import DEFAULT_INDEX_PATH, PageCharacterDetector

from pipeline.ocr.engine import get_ocr_engine, run_ocr_on_image


def _find_inducks_db() -> Optional[Path]:
    candidate = DATA_DIR / "inducks-db" / "inducks.sqlite"
    return candidate if candidate.is_file() else None


def _load_character_patterns(known_codes: Set[str]) -> List[Tuple[re.Pattern, str]]:
    """Construit les motifs OCR de noms de personnages depuis inducks_charactername."""
    db_path = _find_inducks_db()
    if not db_path or not known_codes:
        return []
    pairs: List[Tuple[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    with sqlite3.connect(db_path) as conn:
        for code, name in conn.execute(
            "SELECT charactercode, charactername FROM inducks_charactername WHERE charactername IS NOT NULL"
        ):
            if code not in known_codes:
                continue
            clean = re.sub(r"\s*\([^)]*\)\s*", " ", str(name)).strip()
            if len(clean) < 4:
                continue
            key = (clean.lower(), code)
            if key not in seen:
                seen.add(key)
                pairs.append((clean, code))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return [(re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE), code) for name, code in pairs]


def extract_ocr_lines(img: Image.Image, lang: str = "it") -> List[str]:
    """Extrait le texte lisible d'une image PIL via le moteur PP-OCRv6 centralisé."""
    ocr = get_ocr_engine(lang)
    if not ocr:
        return []
    try:
        arr = np.array(img.convert("RGB"))
        return [item["text"] for item in run_ocr_on_image(ocr, arr) if item.get("text")]
    except Exception:
        pass
    return []


class MultiModalCharacterFusion:
    def __init__(self, index_path: str = DEFAULT_INDEX_PATH):
        self.detector = PageCharacterDetector(index_path=index_path)
        self._character_patterns = _load_character_patterns(set(self.detector.matcher.hero_counts))
        self._coappear_cache: Dict[str, Set[str]] = {}

    def _coappearing_characters(self, title_hero: str) -> Set[str]:
        if not title_hero or title_hero == "--":
            return set()
        if title_hero in self._coappear_cache:
            return self._coappear_cache[title_hero]
        db_path = _find_inducks_db()
        if not db_path:
            self._coappear_cache[title_hero] = set()
            return set()
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT a2.charactercode
                FROM inducks_appearance a1
                JOIN inducks_appearance a2 ON a1.storyversioncode = a2.storyversioncode
                WHERE a1.charactercode = ?
                """,
                (title_hero,),
            ).fetchall()
        co = {r[0] for r in rows if r and r[0]}
        self._coappear_cache[title_hero] = co
        return co

    def detect_title_hero(
        self,
        first_page_img: Image.Image,
        splash_title_text: str = "",
        lang: str = "it"
    ) -> Tuple[str, str]:
        """
        Détermine le Title Hero (colonne hero Bolderbast) selon la règle stricte :
        1. OCR du texte du titre imprimé dans les 30% supérieurs de la page 1.
        2. Détection visuelle du logo/macaron dans le bandeau supérieur.
        3. Si aucun héros dans le titre : '--'.
        Retourne : (hero_code, titre_detecte)
        """
        pw, ph = first_page_img.size
        title_banner = first_page_img.crop((0, 0, pw, int(ph * 0.32)))

        # 1. OCR textuel direct dans le bandeau de titre
        banner_lines = extract_ocr_lines(title_banner, lang=lang)
        full_banner_text = " ".join(banner_lines) if banner_lines else splash_title_text

        for line in banner_lines:
            if len(line.strip()) < 30:
                for pat, code in self._character_patterns:
                    if pat.search(line):
                        return code, line.strip()

        if full_banner_text:
            for pat, code in self._character_patterns:
                if pat.search(full_banner_text):
                    return code, full_banner_text

        # 2. Détection visuelle du logo/tête dans le bandeau supérieur
        banner_detections = self.detector.detect_in_panel(title_banner, min_score=0.76)
        if banner_detections:
            return banner_detections[0]["hero"], full_banner_text

        return "--", full_banner_text

    def analyze_story(
        self,
        page_images: List[Image.Image],
        dialogue_texts: Optional[Dict[int, List[str]]] = None,
        splash_title_text: str = "",
        lang: str = "it",
        min_score: float = 0.70
    ) -> Tuple[str, List[str], Dict[str, any]]:
        """
        Analyse complète d'une histoire par fusion multi-modale :
        Retourne (title_hero, [xapp_sorted], details)
        """
        num_pages = len(page_images)
        if num_pages == 0:
            return "--", [], {}

        # 1. Détermination du Title Hero sur la page 1
        title_hero, title_text = self.detect_title_hero(
            page_images[0], splash_title_text=splash_title_text, lang=lang
        )

        # 2. Graphe de co-apparitions Inducks depuis le héros de titre (si disponible)
        coappearing = self._coappearing_characters(title_hero)

        # 3. Analyse visuelle de toutes les cases
        visual_appearances: Dict[str, int] = {}
        visual_panel_appearances: Dict[str, Set[Tuple[int, int]]] = {}
        visual_max_scores: Dict[str, float] = {}
        all_page_detections = []
        all_panels = []

        for p_idx, page_img in enumerate(page_images, start=1):
            page_res = self.detector.analyze_page(page_img, min_score=min_score)
            all_panels.extend(page_res["panels"])

            for det in page_res["all_detections"]:
                h = det["hero"]
                raw_score = det["score"]
                panel_idx = det.get("panel_index", 1)

                # Pondération par le graphe de co-apparitions Inducks :
                score = raw_score
                if coappearing:
                    if h in coappearing:
                        score += 0.03
                    else:
                        score -= 0.12

                det["adjusted_score"] = score
                all_page_detections.append(det)

                if score >= min_score:
                    visual_appearances[h] = visual_appearances.get(h, 0) + 1
                    if h not in visual_panel_appearances:
                        visual_panel_appearances[h] = set()
                    visual_panel_appearances[h].add((p_idx, panel_idx))
                    visual_max_scores[h] = max(visual_max_scores.get(h, 0.0), score)

        # 4. OCR des dialogues si non fourni
        ocr_counts: Dict[str, int] = {}
        if dialogue_texts is None:
            dialogue_texts = {}
            for p_idx, page_img in enumerate(page_images, start=1):
                lines = extract_ocr_lines(page_img, lang=lang)
                if lines:
                    dialogue_texts[p_idx] = lines

        if dialogue_texts:
            all_dialogue = " ".join(
                line for lines in dialogue_texts.values() for line in lines
            )
            for pat, code in self._character_patterns:
                matches = len(pat.findall(all_dialogue))
                if matches > 0:
                    ocr_counts[code] = ocr_counts.get(code, 0) + matches

        # 5. Consolidation et validation de la liste XAPP
        # Seuil minimal de cases distinctes : 1 case pour splash page unique, 2 cases sinon
        total_panels_count = len(all_panels)
        min_cases = 1 if total_panels_count <= 1 else 2
        validated_xapp: Set[str] = set()

        all_candidates = set(visual_panel_appearances.keys()) | set(ocr_counts.keys())

        for cand in all_candidates:
            v_panels = len(visual_panel_appearances.get(cand, set()))
            v_score = visual_max_scores.get(cand, 0.0)
            t_cnt = ocr_counts.get(cand, 0)

            # 1. Filtre co-apparition Inducks : hors-graphe rejeté sans citation explicite
            if coappearing and cand not in coappearing and t_cnt == 0:
                continue

            # 2. Personnages non-majeurs (1-shot / longue traîne) : rejetés sauf mention dialogue
            is_major = self.detector.matcher.hero_counts.get(cand, 0) >= 10
            if not is_major:
                if t_cnt >= 1:
                    validated_xapp.add(cand)
                elif v_panels >= 2 and v_score >= 0.88:
                    validated_xapp.add(cand)
                continue

            # 3. Personnages majeurs de l'univers :
            # Mentionné dans les dialogues (ex: Oncle Picsou ou Daisy cités dans l'histoire)
            if t_cnt >= 1:
                validated_xapp.add(cand)
            # Ou vu visuellement sur au moins min_cases distinctes
            elif v_panels >= min_cases and v_score >= min_score:
                # Éviter la confusion classique PK (Fantomiald) vs DD (Donald)
                if cand == "PK" and title_hero != "PK" and ("DD" in visual_panel_appearances or title_hero == "DD"):
                    continue
                # Éviter la confusion Popop (FE) vs DD si Popop n'est pas cité
                if cand == "FE" and title_hero != "FE" and ("DD" in visual_panel_appearances or title_hero == "DD") and t_cnt == 0:
                    continue
                validated_xapp.add(cand)

        # Règle Dizni #210 : si un Title Hero est défini (différent de '--'), il DOIT être dans xapp
        if title_hero and title_hero != "--":
            validated_xapp.add(title_hero)

        # Tri alphabétique standard Bolderbast
        xapp_sorted = sorted(list(validated_xapp))
        xapp_str = ",".join(xapp_sorted)  # Strictement sans espace : DD,HDL,US

        details = {
            "title_hero": title_hero,
            "title_text": title_text,
            "xapp_str": xapp_str,
            "xapp_tag": f"[xapp:{xapp_str}]" if xapp_str else "",
            "coappearing_count": len(coappearing),
            "visual_appearances": visual_appearances,
            "visual_max_scores": visual_max_scores,
            "ocr_counts": ocr_counts,
            "total_pages": num_pages,
            "panels": all_panels,
            "all_detections": all_page_detections
        }

        return title_hero, xapp_sorted, details
