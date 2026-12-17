# Vision & Transcript

Moteur unifié de **vision par ordinateur, datasets Inducks, OCR et recherche sémantique** pour l'écosystème DisneyComicsHub (`inducks-dbi`, `Archiving-Helper`, `DisneyComicsWatcher`, `InducksButBetter`).

> **Note d'architecture** : `transcript` a été fusionné dans `apps/vision/`. Ce dépôt regroupe désormais le pipeline Python (`pipeline/vision/`, `pipeline/ocr/`, `pipeline/core/`), le serveur Express/FTS5 (`server/`), l'interface Vue (`client/`), le Worker Cloudflare public (`worker/`) et le lanceur (`start.cmd`).

## Structure

```text
vision/
├── pipeline/
│   ├── core/                     # Extraction archives (CBZ/CBR), mémoire, orchestrateur
│   ├── ocr/                      # PaddleOCR, normalisation et clustering des bulles
│   ├── vision/
│   │   ├── bridge.py, characters.py, inducks_fusion.py, panels.py, search_character.py, speakers.py, visualizer.py
│   │   ├── build_cover_embeddings.py         # Index vectoriel DINOv2 des couvertures (cover_embeddings.npz)
│   │   ├── build_story_embeddings.py         # Index vectoriel DINOv2 des 1res pages d'histoires (story_embeddings.npz, float16)
│   │   ├── build_inducks_vision_dataset.py   # Collecte mono-personnage (c + i <= 1p) -> character_embeddings.npz
│   │   ├── embeddings_builder.py             # Extraction DINOv2 + assainissement + centroïdes
│   │   ├── tools/                            # Prototypes, démo Gradio & benchmarks
│   │   │   ├── benchmark_vision.py
│   │   │   ├── demo_app.py
│   │   │   ├── prepare_yolo_dataset.py
│   │   │   ├── test_bg_isolation.py
│   │   │   ├── test_birefnet.py
│   │   │   └── test_gdino_sam2.py
│   │   └── data/                             # Données locales de benchmark / debug
│   ├── models/                               # Modèles et index vectoriels (character_embeddings.npz, yolov8n.pt, sam2_t.pt…)
│   └── cli.py                                # Point d'entrée CLI (python -m pipeline.cli)
├── server/                       # Serveur Node.js / Express :3001 (API REST, SQLite FTS5, sync Turso, ocr_worker.py)
├── client/                       # Interface web Vite + Vue :5173 (recherche plein texte + lecture structurée)
├── worker/                       # API Edge Cloudflare Worker (lecture Turso 24h/24 pour InducksButBetter)
├── start.cmd                     # Lanceur tout-en-un (TelDrive + API :3001 + OCR GPU + indexation)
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

# 3bis. Index vectoriels DINOv2 des couvertures et 1res pages d'histoires (reprise auto via .ckpt.npz)
python pipeline\vision\build_cover_embeddings.py --workers 4
python pipeline\vision\build_story_embeddings.py --workers 4

# 4. Benchmark de non-régression
python pipeline\vision\tools\benchmark_vision.py

# 5. Interface web interactive (glisser-déposer image ou CBZ)
python pipeline\vision\tools\demo_app.py
python pipeline\vision\tools\demo_app.py --share   # lien public partageable
```

## Transcript (OCR, API & Recherche)

```powershell
# Lancer tout l'ensemble (TelDrive + API :3001 + OCR GPU + indexation)
start.cmd

# Ou manuellement depuis apps/vision/server :
node scripts/index-library.js       # recense les archives (.cbr/.cbz)
node scripts/segment-library.js     # rattache les pages aux entrées Inducks
py -3.12 ocr_worker.py --continuous # OCR PaddleOCR GPU + pipeline v2
node index.js                       # API REST locale (http://localhost:3001)
npm test                            # tests de non-régression (node --test)

# Interface web Vue (port 5173)
pnpm --filter @disney/vision-client dev
```
