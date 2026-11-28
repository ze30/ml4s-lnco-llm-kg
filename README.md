# Local-LLM Knowledge Graphs for VR Meditation Interviews

EPFL CS-433 (Machine Learning) — Project 2 (ML for Science), in collaboration with Prof. Olaf Blanke's **Laboratory of Cognitive Neuroscience (LNCO)**.

Built on Bruno Herbelin's [`interview_analysis`](https://github.com/brunoherbelin/interview_analysis) pipeline (MIT License; original documentation archived in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)).

## Goal

In LNCO's Meditation OBE study, participants complete guided VR meditation under synchronous and asynchronous visuo-vestibular conditions followed by semi-structured interviews. The existing pipeline extracts per-interview Knowledge Graphs with `Text2AMR2FRED` (`src/text/knowledge_graph.py`) to feed downstream opinion mining, clustering, and statistical contrasts (`src/analysis/`).

This project replaces and benchmarks `Text2AMR2FRED` with a fully local LLM-based Knowledge Graph extraction pipeline, preserving participant privacy while evaluating intrinsic graph quality and downstream analytical utility.

## Setup

Requires **Python 3.11** and a local OpenAI-compatible LLM server (default: [Ollama](https://ollama.com/) at `http://localhost:11434/v1`; compatible with vLLM on GPU servers by updating `llm.base_url` in `configs/config.json`).

```bash
git clone git@github.com:ze30/ml4s-lnco-llm-kg.git
cd ml4s-lnco-llm-kg

# Conda (recommended)
conda env create -f environment.yml
conda activate ml4s-lnco-llm-kg

# Or venv with Python 3.11
# python3.11 -m venv venv && source venv/bin/activate && pip install -r requirements.txt

cp configs/config.example.json configs/config.json
```

Unzip `LNCO_MeditationOBE_transcriptions.zip` into `data/processed/transcriptions/` so participant folders sit at `data/processed/transcriptions/VM05/`, `VM06/`, ..., `VM43/`. Never commit files under `data/` or `configs/config.json`.

## Workflow

Work on feature branches (`git checkout -b feat/<name>`) and merge into `main` via Pull Requests. For full documentation of the baseline pipeline stages and analysis scripts, refer to [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md).
