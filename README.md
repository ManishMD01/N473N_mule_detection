# N473N AI Money Mule Detection

An end-to-end, synthetic demonstration system for detecting and investigating bank
account activity associated with money mule networks. It combines heterogeneous graph
analytics, gradient-boosted machine learning with calibration and SHAP explanations, and
an LLM-assisted investigation co-pilot that produces a risk narrative and a draft Suspicious
Activity Report (SAR). A FastAPI backend and Streamlit dashboard expose the results.

> **Important:** all data is synthetic. This project is an architectural and analytical
> demonstration, not a certified compliance or law-enforcement product. Do not use it for
> real decisions without independent validation, legal review, and appropriate governance.

## Features

- Synthetic generator with embedded typologies: rapid pass-through/layering, smurfing/
  structuring, dormant-to-active spikes, and shared device/IP infrastructure, plus
  legitimate controls and unwitting/deceived/complicit labels.
- Heterogeneous NetworkX graph with account, device, and IP nodes and transaction edges.
- Graph features: PageRank, degree/strength ratios, betweenness, Louvain communities,
  strongly connected components, 2-/3-cycle motifs, and shared-infrastructure counts.
- Behavioral features: velocity, hold time, pass-through ratio, balance volatility,
  dormancy, large/sub-threshold transaction counts, and after-hours activity.
- XGBoost classifier with class weighting, optional SMOTE, probability calibration,
  PR-AUC/ROC-AUC evaluation, and SHAP explanations.
- LLM investigator triggered above a threshold (default 0.75) with a Pydantic-validated
  JSON output. A deterministic mock/fallback report is used when no API key is available.
- FastAPI endpoints: `/ingest`, `/score/{account_id}`, `/network/{account_id}`,
  `/investigate/{account_id}`, `/flagged`, `/health`, and `/model/metrics`.
- Streamlit dashboard with flagged accounts, account summaries, interactive subgraphs,
  SHAP drivers, model metrics, and investigation/SAR reports.
- SQLite persistence for scores and reports; JSON dataset/artifact files for the pipeline.

## Project structure

```text
N473N_mule_detection/
├── configs/{default.yaml,model.yaml}
├── data/{raw,synthetic,processed,reports}
├── src/n473n/
│   ├── ingestion/     # Pydantic schemas, synthetic generator, validation, pipeline
│   ├── graph/         # heterogeneous graph builder and structural features
│   ├── ml/            # feature assembly, training, calibration, inference, SHAP
│   ├── llm/           # OpenAI-compatible client, prompts, investigator, mock fallback
│   ├── api/           # FastAPI app, schemas, dependencies, routes
│   ├── store/         # SQLite repository
│   └── ui/            # Streamlit dashboard and plotting helpers
├── scripts/           # generate, train, demo
├── tests/             # pytest suite
├── artifacts/models/  # trained model, calibrator, metadata
└── configs/
```

## Installation

The fastest way to get up and running is the provided `install.sh` script. It
verifies Python 3.11+, creates a virtual environment, installs the package and
dev dependencies, generates a synthetic dataset, trains/calibrates the model,
and runs an end-to-end demo.

```bash
# Clone (if needed) and run the full installer
git clone <repo-url> N473N_mule_detection
cd N473N_mule_detection

bash install.sh        # full install + data generation + model training + demo
bash install.sh --no-demo  # install only; skip the demo run
```

### Manual installation

Prefer manual steps? Follow the commands below instead.

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Generate synthetic data, train/calibrate the model, and run an end-to-end demo
python scripts/generate_data.py --force
python scripts/train_model.py --regenerate
python scripts/run_demo.py
```

Or use the Makefile:

```bash
make dev
make generate
make train
make demo
```

### Environment variables

Create a `.env` (the installer copies `.env.example` for you). Adjust as needed:

- `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `LLM_MODEL`: optional LLM access. If absent,
  the system uses the deterministic mock investigator.
- `MULE_DATA_DIR`, `MULE_ARTIFACTS_DIR`: override data/model paths.

### API

```bash
uvicorn n473n.api.app:app --reload
# docs: http://localhost:8000/docs
```

Example workflow:

```bash
# Score an account
curl http://localhost:8000/score/ACC00001

# Inspect its 2-hop transaction/entity subgraph (bounded to 300 nodes by default)
curl "http://localhost:8000/network/ACC00001?depth=2"

# Request a larger bounded neighborhood (maximum 2000 nodes)
curl "http://localhost:8000/network/ACC00001?depth=3&max_nodes=2000"

# Request an investigation (409 if below threshold unless force=true)
curl -X POST "http://localhost:8000/investigate/ACC00001?force=true"

# List flagged accounts
curl "http://localhost:8000/flagged?threshold=0.75&limit=25"

# Ingest a dataset JSON file or regenerate synthetic data
curl -X POST -F "file=@data/synthetic/dataset.json" http://localhost:8000/ingest
curl -X POST "http://localhost:8000/ingest?regenerate=true&num_accounts=600&observation_days=180"
```

### Dashboard

```bash
streamlit run src/n473n/ui/app.py
```

The dashboard builds the same service in-process. Use the sidebar to change the
investigation threshold, inspect accounts, explore 1-3 hop subgraphs, review SHAP
drivers, and run investigations. If no LLM key is configured, reports are clearly marked
as `mock` with a `fallback_reason`.

## Configuration

`configs/default.yaml` controls dataset size, typology weights, model hyper-parameters,
calibration, thresholds, and LLM settings. `configs/model.yaml` lists feature groups and
SHAP settings.

Environment variables:

- `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `LLM_MODEL`: optional LLM access. If absent, the
  system uses the deterministic mock investigator.
- `MULE_DATA_DIR`, `MULE_ARTIFACTS_DIR`: override data/model paths.

The LLM is prompted for structured JSON and validated against `InvestigationReport`.
Failures, invalid JSON, or missing credentials fall back to a deterministic mock report.

## Pipeline overview

1. **Generate** accounts, KYC profiles, devices, IPs, and transactions with embedded
   mule behavior and legitimate controls. Labels record typology, complicity, confidence,
   and notes.
2. **Build** a heterogeneous graph and compute structural/motif features.
3. **Assemble** behavioral and static features; split train/calibration/test with
   stratification; train XGBoost with class weighting (optional SMOTE); calibrate
   probabilities with isotonic regression (or sigmoid fallback); evaluate PR-AUC/ROC-AUC.
4. **Score** every account and compute top SHAP drivers for selected accounts.
5. **Investigate** accounts above the threshold: build an evidence pack (KYC summary,
   behavior, graph/subgraph, top SHAP drivers), call the LLM, validate JSON, and cache the
   report. Mock fallback is used when needed.
6. **Serve** via FastAPI and Streamlit; scores/reports persist in SQLite.

## Testing

```bash
pytest
```

The suite covers generator invariants, graph features, training/inference/calibration,
SHAP explanations, mock investigation reports, and FastAPI endpoints.

## Operational notes

- Graph features are computed on the full graph (transductive), which is common for
  network fraud but must be handled carefully in production to avoid leakage.
- The current model is trained on synthetic data and is not production-ready.
- For real deployments, replace synthetic ingestion with audited transaction feeds,
  enforce access control/privacy, monitor drift, validate thresholds with compliance,
  and keep human review in the loop.
- LLM outputs are drafts for analysts, not autonomous filing decisions.

## License

See `LICENSE`.
