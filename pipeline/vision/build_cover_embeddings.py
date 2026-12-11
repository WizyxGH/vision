"""
Génère pipeline/models/cover_embeddings.npz en streaming RAM (0 image sur disque)
à partir des couvertures Inducks (sitecode='webusers', position='a', pagenumber='1').
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import urllib.request
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = VISION_DIR.parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from build_inducks_vision_dataset import find_default_db  # noqa: E402

DEFAULT_OUT_NPZ = PIPELINE_DIR / "models" / "cover_embeddings.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Construit cover_embeddings.npz en streaming RAM.")
    parser.add_argument("--db", type=Path, default=find_default_db(), help="Chemin vers inducks_cache.db")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_NPZ, help="Fichier .npz de sortie")
    parser.add_argument("--limit", type=int, default=0, help="Nombre max de couvertures (0 = toutes, défaut: 0)")
    parser.add_argument("--workers", type=int, default=8, help="Threads de téléchargement (défaut: 8)")
    parser.add_argument("--batch-size", type=int, default=32, help="Taille des batchs DINOv2 (défaut: 32)")
    args = parser.parse_args()

    if not args.db or not args.db.exists():
        print(f"Erreur : base Inducks introuvable ({args.db}).", file=sys.stderr)
        sys.exit(1)

    from inducks_dbi.vision import build_cover_index

    conn = sqlite3.connect(str(args.db))

    def _query(sql: str, params=()):
        return conn.execute(sql, params).fetchall()

    def _fetch(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "DisneyComicsHub-CoverIndex/1.0"})
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            return resp.read()

    try:
        n = build_cover_index(
            _query,
            _fetch,
            args.out,
            limit=args.limit,
            workers=args.workers,
            batch_size=args.batch_size,
        )
        print(f"Terminé : {n} couvertures indexées dans {args.out}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
