# Data Science & ML Pipeline for Socio‑Technical Systems (SPO)

This repository contains a **teaching‑oriented, end‑to‑end pipeline** for socio‑technical analytics built around the SPO lens — **Structure → Process → Outcomes** — with a dedicated **Feedback** layer for robustness and governance.

**Primary notebook:** `DS_ML_Pipeline_for_Socio_Technical_Systems_SPO.ipynb`

---

## Why this project?
- **Practical**: shows how to go from messy event data to daily forecasts and risk signals.
- **Explainable**: integrates model diagnostics (feature importance, PDPs/ICE, SHAP) and error analysis.
- **Operational**: focuses on questions like *“How many calls tomorrow?”* and *“What is the probability of a surge?”*
- **Maintainable**: includes feedback loops (drift checks, recalibration windows, backtesting) and reproducible setup.

## Quickstart
```bash
# 1) Create and activate a virtual environment
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

# 2) Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3) Launch the notebook
jupyter notebook DS_ML_Pipeline_for_Socio_Technical_Systems_SPO.ipynb
```

> **Data loading:** The notebook attempts KaggleHub or local paths (e.g., `data/911.csv`). If unavailable, it may fall back to sample data (if bundled). Update the paths in the first data cell if needed.

## Notebook Outline (auto‑extracted)
Below is an outline of headings detected in the notebook to help you navigate:

- [Data Science & ML Pipeline for Socio-Technical Systems (Annotated)](#data-science-&-ml-pipeline-for-socio-technical-systems-(annotated))
  - [Table of Contents](#table-of-contents)
  - [1) Structure: Representation & Modeling <a id="structure"></a>](#1)-structure-representation-&-modeling-<a-id="structure"><-a>)
    - [Install packages and access the data](#install-packages-and-access-the-data)
    - [First data discovery](#first-data-discovery)
  - [2) Process: Topics, Spatial Embeddings and Dynamic Behavior <a id="process"></a>](#2)-process-topics,-spatial-embeddings-and-dynamic-behavior-<a-id="process"><-a>)
    - [Topic modeling](#topic-modeling)
    - [Spatial embeddings](#spatial-embeddings)
    - [Spectral embedding](#spectral-embedding)
    - [Dynamic Behavior: Flow analysis](#dynamic-behavior-flow-analysis)
  - [3) Outcome: Predicting the target, evaluating predictions and the explanations <a id="outcomes"></a>](#3)-outcome-predicting-the-target,-evaluating-predictions-and-the-explanations-<a-id="outcomes"><-a>)
    - [Modeling pipeline for continuous target](#modeling-pipeline-for-continuous-target)
    - [Modeling pipeline for binary target](#modeling-pipeline-for-binary-target)
  - [4) Feedback Loops: Online Learning & Drift <a id='feedback'></a>](#4)-feedback-loops-online-learning-&-drift-<a-id='feedback'><-a>)
    - [Prepare online-friendly models](#prepare-online-friendly-models)
    - [B. The Online Loop (simulate one day at a time)](#b-the-online-loop-(simulate-one-day-at-a-time))
    - [C. Simple Drift Detector (Page–Hinkley–lite)](#c-simple-drift-detector-(page–hinkley–lite))
  - [5) Appendix: Environment & Augmentation Plan <a id='appendix'></a>](#5)-appendix-environment-&-augmentation-plan-<a-id='appendix'><-a>)
    - [Augmentation Plan](#augmentation-plan)

## What the notebook demonstrates
- **Structure**: embeddings, feature engineering (temporal + spatial), graph structures, topic models.
- **Behavior**: pattern mining and sequence‑aware analysis to explain *drivers of behavior*.
- **Outcomes**: supervised models for (i) **next‑day call forecasts** and (ii) **surge probability**.
- **Feedback loops**: model monitoring (**drift**, **stability**), sliding‑window backtests, and recalibration strategies.

## Models & Evaluation
- Forecasting (regression): Baselines → Ridge/Lasso/ElasticNet → Random Forest/GBR → (optional) LightGBM/XGBoost.
- Classification (surge): Logistic/Calibrated models → Tree ensembles.
- **Time‑aware validation** (rolling/blocked CV), **error calibration**, and **period‑specific accuracy** (e.g., weekday/seasonal windows).

## Reproducibility & Project Structure
```
.
├─ DS_ML_Pipeline_for_Socio_Technical_Systems_SPO.ipynb
├─ data/                  # put raw or processed inputs here (e.g., 911.csv)
├─ models/                # saved models, metrics, artifacts
├─ reports/               # figures, tables, exportable summaries
├─ requirements.txt
└─ README.md
```
- Set a **random seed** in model cells where supported.
- Save intermediate artifacts in `models/` and plots in `reports/` to organize outputs.

## Tips for adaptation
- Replace the example dataset with your domain data (e.g., control rooms, healthcare operations).
- Keep the **time‑aware CV** intact; adjust seasonal dummies/cyclical encodings to your cadence.
- Start simple, then add complexity (graph features, topic embeddings, hierarchical models).

## License

MIT License

Copyright (c) 2025 Léon Sobrie

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

