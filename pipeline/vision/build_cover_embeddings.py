"""
Génère pipeline/models/cover_embeddings.npz en streaming RAM (0 image sur disque)
à partir des couvertures Inducks (sitecode='webusers', pagenumber='1').
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Callable

import requests
from requests.adapters import HTTPAdapter

VISION_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = VISION_DIR.parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from build_inducks_vision_dataset import find_default_db  # noqa: E402

DEFAULT_OUT_NPZ = PIPELINE_DIR / "models" / "cover_embeddings.npz"


def run_embedding_builder(
    description: str,
    default_out: Path,
    user_agent: str,
    builder_fn: Callable,
    *,
    with_max_per_story: bool = False,
) -> int:
    """Shared CLI, SQLite connection, and keep-alive HTTP fetcher for DINOv2 index builders."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--db", type=Path, default=find_default_db(), help="Chemin vers inducks.sqlite / inducks_cache.db")
    parser.add_argument("--out", type=Path, default=default_out, help="Fichier .npz de sortie")
    parser.add_argument("--limit", type=int, default=0, help="Nombre max de scans (0 = tous, défaut: 0)")
    if with_max_per_story:
        parser.add_argument("--max-per-story", type=int, default=0, help="Scans max par storycode (0 = tous, défaut: 0)")
    parser.add_argument("--workers", type=int, default=12, help="Threads de téléchargement (défaut: 12)")
    parser.add_argument("--batch-size", type=int, default=64, help="Taille des batchs DINOv2 (défaut: 64)")
    parser.add_argument("--no-resume", action="store_true", help="Ignorer un éventuel checkpoint et repartir de zéro")
    args = parser.parse_args()

    if not args.db or not args.db.exists():
        print(f"Erreur : base Inducks introuvable ({args.db}).", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(str(args.db))
    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "sess", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": user_agent})
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            tls.sess = sess
        return sess

    def _query(sql: str, params=()):
        return conn.execute(sql, params).fetchall()

    def _fetch(url: str) -> bytes:
        resp = _get_session().get(url, timeout=12.0)
        resp.raise_for_status()
        if not resp.headers.get("content-type", "").startswith("image/"):
            return b""
        return resp.content

    kwargs = {
        "limit": args.limit,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "resume": not args.no_resume,
    }
    if with_max_per_story:
        kwargs["max_per_story"] = args.max_per_story

    try:
        n = builder_fn(_query, _fetch, args.out, **kwargs)
        print(f"Terminé : {n} entrées indexées dans {args.out}")
        return n
    finally:
        conn.close()


def main() -> None:
    from inducks_dbi.vision.vision import build_cover_index

    run_embedding_builder(
        "Construit cover_embeddings.npz en streaming RAM.",
        DEFAULT_OUT_NPZ,
        "DisneyComicsHub-CoverIndex/1.0",
        build_cover_index,
    )


if __name__ == "__main__":
    main()
