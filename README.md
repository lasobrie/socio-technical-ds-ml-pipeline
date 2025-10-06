# Data Science & ML Pipeline for Socio‑Technical Systems

A reproducible, teaching‑oriented project that walks through a full **socio‑technical pipeline** using open 911 call data:
**Problem → Structure → Process → Outcomes → Feedback**.

Included notebook: `notebooks/DS_ML_Pipeline_for_Socio_Technical_Systems_SPO.ipynb`

## What’s inside
- Problem framing (daily forecasting for staffing)
- Structure (topics, graphs/embeddings, spatial features, temporal memory)
- Process (time‑aware CV; Ridge, RF, GBR, SVR; LightGBM optional)
- Outcomes (efficiency, equity, resilience) + XAI (Permutation Importance, PDP, SHAP)
- Feedback loops (online learning, recalibration, drift)

## Setup
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```bash
jupyter notebook notebooks/DS_ML_Pipeline_for_Socio_Technical_Systems_SPO.ipynb
```

Data loading tries KaggleHub → local `data/911.csv` → bundled sample if present.

## Requirements
See `requirements.txt`. If `lightgbm` gives build trouble, comment it out or install a prebuilt wheel.

## License
MIT (add a LICENSE file if you plan to publish).
