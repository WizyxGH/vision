"""
Génère pipeline/models/story_embeddings.npz en streaming RAM (0 image sur disque)
à partir des premières pages d'histoires Inducks (sitecode='webusers', pagenumber='1',
position!='a', kind='n').
"""
from __future__ import annotations

import sys
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = VISION_DIR.parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from build_cover_embeddings import run_embedding_builder  # noqa: E402

DEFAULT_OUT_NPZ = PIPELINE_DIR / "models" / "story_embeddings.npz"


def main() -> None:
    from inducks_dbi.vision.vision import build_story_index

    run_embedding_builder(
        "Construit story_embeddings.npz en streaming RAM.",
        DEFAULT_OUT_NPZ,
        "DisneyComicsHub-StoryIndex/1.0",
        build_story_index,
        with_max_per_story=True,
    )


if __name__ == "__main__":
    main()
