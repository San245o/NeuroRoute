# NeuroRoute

Budget-aware adaptive inference and routing system built on **Laya / VegaML**, **FastAPI**, **SQLite**, **React/TypeScript**, and hosted model APIs (Gemini, NVIDIA NIM, optional Groq).

## Architecture

- **Routing** (`backend/neuroroute/routing/`): `LayaRouter` (`laya.Agent(vegaml=True)` or classic checkpoints) and `RuleRouter` baseline answer typed routing questions (`model_role`, `retrieval`, `calculator`) with conformal uncertainty (`needs_review`, `abstain`, `unbound`).
- **Planning & Registry** (`backend/neuroroute/planning/`): Typed component registry (`retrieve`, `calculate`, `extract_image`, `transcribe`, `generate`, `verify`), cycle/schema validator, and bounded plan extension.
- **Execution & Budgets** (`backend/neuroroute/execution/`): Asynchronous state machine (`RunExecutor`), atomic call/token/USD reservation (`BudgetTracker`), and sequenced SQLite-backed SSE event streaming (`RunEventBus`).
- **Verification & Recovery** (`backend/neuroroute/components/verify.py`): Deterministic checks (non-empty answer, citation existence + lexical grounding, arithmetic consistency) plus optional independent verifier model checks (`nvidia/nemotron-3-ultra-550b-a55b`).
- **Frontend** (`frontend/`): Local React + TypeScript UI with Workspace, Execution Trace, History, Evaluation, and Policies views.

## Local Setup (Windows)

1. Create `.venv`, install GPU PyTorch (`cu130` for RTX 50-series) and dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu130
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
2. Copy `.env.example` to `.env`, set `GEMINI_API_KEY` / `NVIDIA_API_KEY` (and optional `GROQ_API_KEY`), and run model discovery to choose verified IDs:
   ```powershell
   .\.venv\Scripts\python.exe experiments\probe_models.py
   ```
3. Run tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
4. Launch backend + frontend locally:
   ```powershell
   .\launch.ps1
   ```
   Open `http://127.0.0.1:5173`.

## Experiments (Milestones 6–7)

```powershell
# 1. Create group-disjoint splits
.\.venv\Scripts\python.exe experiments\create_splits.py

# 2. Evaluate baselines on validation
.\.venv\Scripts\python.exe experiments\evaluate.py --system fixed-fast --split validation
.\.venv\Scripts\python.exe experiments\evaluate.py --system fixed-strong --split validation
.\.venv\Scripts\python.exe experiments\evaluate.py --system rule-baseline-v1 --split validation
.\.venv\Scripts\python.exe experiments\evaluate.py --system laya-unadapted --split validation

# 3. Collect multi-path outcomes on training & calibration splits
.\.venv\Scripts\python.exe experiments\collect_outcomes.py --split training
.\.venv\Scripts\python.exe experiments\collect_outcomes.py --split calibration

# 4. Fit & calibrate Laya/Vega heads
.\.venv\Scripts\python.exe experiments\fit_router.py --policy-id laya-heads-v1

# 5. Evaluate & compare candidate policy
.\.venv\Scripts\python.exe experiments\evaluate.py --system laya-heads-v1 --split validation
.\.venv\Scripts\python.exe experiments\compare.py artifacts\reports\<baseline>.json artifacts\reports\<candidate>.json
```

## Third-Party Components

- **Laya / VegaML**: `laya` and `vegaml` (`nandakishorm/vega-U` backed by `Qwen/Qwen3.5-0.8B`) for non-autoregressive decision routing and conformal calibration.
- **Hosted inference providers**: Google Gemini API and NVIDIA NIM API (and optional Groq API).
