# Vision

Moteur dédié de **vision par ordinateur et datasets Inducks** pour l'écosystème DisneyComicsHub (`inducks-dbi`, `Archiving-Helper`, `DisneyComicsWatcher`, `transcript`).

## Structure

```text
vision/
├── pipeline/
│   ├── vision/
│   │   ├── build_inducks_vision_dataset.py   # Collecte mono-personnage (c + i <= 1p) -> character_embeddings.npz
│   │   ├── embeddings_builder.py             # Extraction DINOv2 + assainissement + centroïdes (--isolate-bg, --sanitize-only, --workers)
│   │   ├── test_bg_isolation.py              # Détourage de fond (rembg isnet-anime + isnet-general-use / GrabCut)
│   │   ├── test_gdino_sam2.py                # Détection open-vocabulary GroundingDINO + segmentation SAM 2
│   │   ├── demo_app.py                       # Interface web Gradio interactive (images & CBZ)
│   │   ├── benchmark_vision.py               # Benchmark F1 de non-régression
│   │   ├── benchmark_cases.json
│   │   └── data/
│   │       ├── references_characters/        # Scans mono-personnage par code Inducks
│   │       └── debug_gdino_sam2/             # Aperçus côte à côte GroundingDINO + SAM 2
│   └── models/
│       ├── character_embeddings.npz          # Index vectoriel DINOv2 personnages
│       ├── cover_dhash_index.json.gz
│       ├── sam2_t.pt                         # Poids SAM 2 Tiny (ultralytics)
│       └── yolov8n.pt
└── requirements.txt
```

## Utilisation rapide

```powershell
# 1. Dataset personnages (incrémental + purge des xapp corrigés)
python pipeline\vision\build_inducks_vision_dataset.py --all-heroes --workers 12 --build-index

# 2. Reconstruction directe en streaming RAM HR (0 image stockée sur disque)
python pipeline\vision\build_inducks_vision_dataset.py --all-heroes --hr --stream --workers 4 --batch-size 32

# 3. Ré-assainir un index sans recalculer DINOv2
python pipeline\vision\embeddings_builder.py --out pipeline\models\character_embeddings.npz --sanitize-only

# 4. Benchmark de non-régression
python pipeline\vision\benchmark_vision.py

# 5. Interface web interactive (glisser-déposer image ou CBZ)
python pipeline\vision\demo_app.py
python pipeline\vision\demo_app.py --share   # lien public partageable
```
