# AI-Powered Maintenance &amp; Operations FTE Copilot
Live: https://ai-fleet-fte-copilot-kcf9749bernf2ququ2gsuw.streamlit.app/

# AI Fleet Maintenance & FTE Copilot

A practical end-to-end AI project built for fleet maintenance and operations. It combines data cleaning, machine learning cost prediction, image inspection, manual Q&A (RAG), and FTE savings tracking inside one Streamlit dashboard.

## Problem (FDE View)
Workshop managers and coordinators waste hours checking spreadsheets, guessing repair costs, reading manuals, and inspecting parts manually.

## What I Built
- **Data Pipeline (`src/data_pipeline.py`)**: Cleans fleet logs with Pandas/NumPy and saves a chart (`data/part_cost_chart.png`).
- **ML Cost Predictor (`src/ml_predictor.py`)**: Predicts repair cost in PKR using Scikit-learn (`RandomForestRegressor`).
- **Visual Inspector (`src/cv_classifier.py`)**: Checks uploaded part images (supports Colab-trained MobileNetV2 with a lightweight fallback).
- **Manual Copilot (`src/rag_engine.py`)**: Answers maintenance questions from `data/fleet_manual.txt` (uses `GEMINI_API_KEY` if set, otherwise local retrieval).
- **FTE Calculator (`src/fte_calculator.py`)**: Estimates monthly hours saved, FTE saved (`monthly_hours_saved / 160`), and PKR savings.
- **Dashboard (`app.py`)**: 4-tab Streamlit app combining all modules.

## Honest Notes
- Baseline fleet data is synthetic for portfolio testing.
- Local inference uses lightweight fallbacks so it runs smoothly on low-RAM laptops.

## Run Locally
```bash
pip install -r requirements.txt
python src/data_pipeline.py
python src/ml_predictor.py
streamlit run app.py
