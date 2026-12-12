# Local-LLM knowledge graphs for VR meditation interviews

EPFL CS-433 Machine Learning Project 2 (ML for science), in collaboration with the **Laboratory of Cognitive Neuroscience (LNCO)**.

Built on Bruno Herbelin's [`interview_analysis`](https://github.com/brunoherbelin/interview_analysis) pipeline (MIT License; original documentation archived in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)).

This project replaces and benchmarks `Text2AMR2FRED` with a local LLM knowledge-graph pipeline while keeping participant transcripts strictly on-device.

## Setup

Use **Python 3.12** (or 3.11) and a local OpenAI-compatible server ([Ollama](https://ollama.com/) bound to `127.0.0.1:11434` with `OLLAMA_NO_CLOUD=1`). Never commit files under `data/` or `configs/config.json`.

```bash
git clone git@github.com:ze30/ml4s-lnco-llm-kg.git
cd ml4s-lnco-llm-kg

python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m nltk.downloader -d .venv/nltk_data wordnet omw-1.4
cp configs/config.example.json configs/config.json
```

Choose a local Ollama model that fits your hardware (you can check [canirun.ai](https://canirun.ai) for what runs well on your RAM/GPU, for example `gpt-oss:20b` on a 24 GB Mac), set `"model"` (and `"reasoning_effort"` if using a thinking model) in `configs/config.json`, then start Ollama locally and pull it:

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_FLASH_ATTENTION=1 ollama serve
ollama pull <your-model>
```

Place the speaker-separated participant folders (`VM05`–`VM43`) under `data/processed/transcriptions/`. Participant interview transcripts are confidential human-subject neuroscience data from EPFL LNCO (Study 4) and are intentionally excluded from this repository; to test the pipeline without lab data, run `.venv-kggen/bin/python -m scripts.run_kggen` (synthetic dialogue) or click **Try fictional example** in `viewer/index.html`.

## Run the local LLM KG pipeline

`--kg-llm` runs extraction (resumable by default) and automatically cleans/deduplicates the resulting graphs into `data/processed/knowledge_graph_llm_canonical/`. Raw model outputs are cached in `data/processed/knowledge_graph_llm/` so you can re-run cleanup standalone (`--canonicalize`) in seconds without re-calling the LLM.

```bash
# Single participant
.venv/bin/python -m src.pipeline.run --kg-llm --vm VM05

# Full cohort (resumable; pass --overwrite to regenerate)
.venv/bin/python -m src.pipeline.run --kg-llm

# Re-run cleanup standalone after tweaking normalization rules
.venv/bin/python -m src.pipeline.run --canonicalize
```

## Evaluation and downstream analysis

```bash
# Compare extractors on graph quality, quote grounding, and optional manual reviews
.venv/bin/python -m src.analysis.kg_benchmark \
  --system amr:data/processed/knowledge_graph \
  --system llm_raw:data/processed/knowledge_graph_llm \
  --system llm_clean:data/processed/knowledge_graph_llm_canonical

# Run Sync/Async, trial order, crossover, and clustering stats on the cleaned LLM graphs
.venv/bin/python -m src.analysis.llm_kg_analysis \
  --input-dir data/processed/knowledge_graph_llm_canonical

# Run canonicalization ablation, LNCO causal/polarity insights, and AMR vs LLM ML benchmark
.venv/bin/python -m src.analysis.canonicalize_ablation
.venv/bin/python -m src.analysis.lnco_insights
.venv/bin/python -m src.analysis.downstream_benchmark
```

## Baselines (Text2AMR2FRED and KGGen)

**Text2AMR2FRED** (one-time AMR parser download):

```bash
AMR_DATA_DIR="$(.venv/bin/python -c 'from pathlib import Path; import amrlib; print(Path(amrlib.__file__).resolve().parent / "data")')"
mkdir -p "$AMR_DATA_DIR"
curl -fL https://github.com/bjascob/amrlib-models/releases/download/parse_xfm_bart_base-v0_1_0/model_parse_xfm_bart_base-v0_1_0.tar.gz \
  | tar -xz -C "$AMR_DATA_DIR"
ln -sfn model_parse_xfm_bart_base-v0_1_0 "$AMR_DATA_DIR/model_stog"

.venv/bin/python -m src.pipeline.run --sentiment --kg --opinions
```

**KGGen** (optional comparison baseline in `scripts/run_kggen.py`): uses an isolated `.venv-kggen` environment from `requirements-kggen.txt` plus NLTK `punkt`/`punkt_tab` so DSPy/LiteLLM dependencies stay separate from `.venv`:

```bash
python3.12 -m venv .venv-kggen
.venv-kggen/bin/python -m pip install -r requirements-kggen.txt
.venv-kggen/bin/python -m nltk.downloader -d .venv-kggen/nltk_data punkt punkt_tab
.venv-kggen/bin/python -m scripts.run_kggen --batch --vm VM18 VM05 VM11 VM42 VM24
```

## Offline graph viewer

```bash
open viewer/index.html
```

Runs fully offline (strict Content Security Policy blocking network calls). Open any `.llm-kg.json` or `.kggen.json` to pan/zoom the graph, sort relations by timeline or citation count, inspect supporting quotes and tags, and grade relations (`Supported` / `Needs fix` / `Unsupported`). Use **Load review (.json)** to reopen a saved review for the same graph and **Export review (.json)** to save it for `kg_benchmark.py --reviews-dir`.

## Repository structure

- `src/text/llm_knowledge_graph.py` — extracts structured relations from transcripts with a local LLM and rejects ungrounded quotes
- `src/text/kg_canonicalize.py` — cleans up raw LLM output (fixes leaked negation words, merges near-identical labels, and combines duplicate edges)
- `src/analysis/kg_benchmark.py` — computes comparison metrics across extractors and tallies exported manual grades from the viewer
- `src/analysis/llm_kg_analysis.py` — runs statistical tests (Sync vs Async, trial order, crossover) and clustering on the cleaned LLM graphs
- `src/analysis/canonicalize_ablation.py` — sweeps embedding models, similarity thresholds, and antonym guards on cached raw LLM graphs
- `src/analysis/lnco_insights.py` — builds the cohort stimulus-to-experience causal map and polarity-aware OBE construct summary
- `src/analysis/downstream_benchmark.py` — compares `Text2AMR2FRED` against the LLM graphs on participant-grouped CV classification and clustering stability
- `src/text/knowledge_graph.py`, `sentiment.py`, `opinions.py`, `src/analysis/*` — upstream baseline pipeline
- `scripts/run_kggen.py` — local KGGen comparison script
- `viewer/index.html` — offline interactive graph viewer and manual review UI
