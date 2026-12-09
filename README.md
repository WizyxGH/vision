# Vision

Moteur dédié de **vision par ordinateur et datasets Inducks** pour l'écosystème DisneyComicsHub (`inducks-dbi`, `Archiving-Helper`, `DisneyComicsWatcher`, `transcript`).

## Structure

```text
vision/
├── pipeline/
│   ├── vision/
│   │   ├── build_inducks_vision_dataset.py   # Collecte mono-personnage (c + i <= 1p) -> character_embeddings.npz
│   │   ├── build_inducks_artist_dataset.py   # Collecte mono-dessinateur + origine -> artist_embeddings.npz
│   │   ├── embeddings_builder.py             # Extraction DINOv2 + assainissement + centroïdes
│   │   ├── test_bg_isolation.py              # Détourage isolé (rembg isnet-anime / GrabCut)
│   │   ├── benchmark_vision.py               # Benchmark F1 de non-régression
│   │   ├── benchmark_cases.json
│   │   └── data/
│   │       ├── references_characters/        # Scans mono-personnage par code Inducks
│   │       ├── references_artists/           # Scans mono-dessinateur (liens durs + multi-persos)
│   │       └── debug_isolated/               # Aperçus côte à côte avant généralisation
│   └── models/
│       ├── character_embeddings.npz          # Index vectoriel DINOv2 personnages
│       ├── artist_embeddings.npz             # Index vectoriel DINOv2 dessinateurs & origines
│       ├── cover_dhash_index.json.gz
│       └── yolov8n.pt
└── requirements.txt
```

## Utilisation rapide

```powershell
# 1. Dataset personnages (incrémental + purge des xapp corrigés)
python pipeline\vision\build_inducks_vision_dataset.py --all-heroes --workers 12 --build-index

# 2. Dataset dessinateurs & origines (réutilise references_characters)
python pipeline\vision\build_inducks_artist_dataset.py --workers 12 --build-index

# 3. Ré-assainir un index sans recalculer DINOv2
python pipeline\vision\embeddings_builder.py --out pipeline\models\character_embeddings.npz --sanitize-only

# 4. Benchmark de non-régression
python pipeline\vision\benchmark_vision.py

# 5. Interface web interactive (glisser-déposer image ou CBZ)
python pipeline\vision\demo_app.py
python pipeline\vision\demo_app.py --share   # lien public partageable
```
