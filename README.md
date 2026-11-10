# Dual-Stage Cascade for Zero-Day Detection in IIoT (UNB CIC DataSense 2025)

SMU M.S. Data Science capstone. Stage 1 (Isolation Forest + LSTM-AE + DeepAnT, trained on benign only) flags anomalies; Stage 2 (LightGBM) classifies known attacks and a confidence/KS trap labels zero-days.

## Setup
    pip install -r iot_cascade/requirements.txt

## Pipeline (raw data -> rotation)
Data is not included (~22 GB). Download DataSense, extract the archives to `./raw/Attack` and `./raw/Benign` (or set `CASCADE_RAW`), then run steps 1-4 from inside `data/` (outputs land in the current directory), e.g. `cd data && python ../scripts/capstone_pipeline_v3.py`. Steps 5+ read `data/all_features_fused_v3.parquet` (override with `CASCADE_DATA`) and write to `results/` (override with `CASCADE_RESULTS`):
1. `capstone_pipeline_v3.py`  pcap + MQTT JSON -> per-second network/sensor feature CSVs
2. `dedupe_network_csvs.py`, `dedupe_sensor_csvs.py`  remove duplicate per-file outputs
3. `reagg_2_pol.py`  CSV -> Parquet + coarser windows
4. `fuse_netsen_v3.py`  fuse network + sensor lanes
5. `run_final_confirmation.py`  7-family zero-day rotation x 3 seeds (the paper's main results)

Extras: `run_no_holdout_multi_seed.py` (all-families ceiling), `run_single_model.py` and `run_supervised_sequence_models.py` (single-model baselines, `--rotation --models cnn,lstm`).

## Demo (no data needed)
    streamlit run iot_cascade/analyst_chat_app.py
Upload `demo/dashboard_artifact.json` in the sidebar. For the AI analyst, point the sidebar at any OpenAI-compatible local server (e.g. LM Studio, `http://127.0.0.1:1234/v1`).

## Layout
- `iot_cascade/`  package (preprocessing, stage1, stage2, orchestration, dashboard, explainers)
- `scripts/`  feature extraction and run scripts
- `demo/`  sample artifact for the dashboard
- `data/`, `results/`  local only (gitignored)
- `documents/EDA.ipynb`, `methods_section_notes.md`  notes
