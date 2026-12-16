# Local-LLM knowledge graphs for VR meditation interviews

EPFL CS-433 Machine Learning Project 2 (ML for science), in collaboration with the Laboratory of Cognitive Neuroscience (LNCO).

Built on Bruno Herbelin's [`interview_analysis`](https://github.com/brunoherbelin/interview_analysis) pipeline (MIT License; original documentation archived in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md)). This project replaces `Text2AMR2FRED` with a local open-weight LLM knowledge-graph pipeline and evaluates it alongside `KGGen`, keeping all participant transcripts strictly on-device.

## Setup

Tested on Python 3.12.7 with a local OpenAI-compatible server ([Ollama](https://ollama.com/) bound to `127.0.0.1:11434` with `OLLAMA_NO_CLOUD=1`). Never commit files under `data/` or `configs/config.json`.

```bash
git clone https://github.com/ze30/ml4s-lnco-llm-kg.git
cd ml4s-lnco-llm-kg

python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m nltk.downloader -d .venv/nltk_data wordnet omw-1.4
cp configs/config.example.json configs/config.json
```

Choose a local Ollama model that fits your hardware (see [canirun.ai](https://canirun.ai)) and set `llm.model` in `configs/config.json` to its exact name. The report uses `gpt-oss:20b` (`temperature: 0.0`, `reasoning_effort: "low"`, `max_tokens: 4096`, `block_segments: 4`) on a 24 GB Apple Silicon laptop.

**Terminal 1:** Start the local server and leave this terminal open while you use the pipeline.

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_FLASH_ATTENTION=1 ollama serve
```

**Terminal 2:** Download the model and run the pipeline commands from the project root. This example uses the model from the report.

```bash
ollama pull gpt-oss:20b
```

If you choose a different model, use its full Ollama name and tag in both places. For example, to use `qwen2.5:7b`, make these two changes.

1. In Terminal 2, replace `ollama pull gpt-oss:20b` with `ollama pull qwen2.5:7b`.
2. In `configs/config.json`, find the `"model"` entry inside `"llm"` and set it to `"model": "qwen2.5:7b"`.

Place diarised participant folders under `data/processed/transcriptions/VMxx/` (`*.SPEAKER_00.transcription.json`, `*.SPEAKER_01.transcription.json`). Because interview transcripts are confidential human-subject neuroscience data belonging to LNCO, they are excluded from this repository. EPFL members wishing to reproduce the full-cohort runs can request access to the dataset by contacting Bruno Herbelin at LNCO (preferred, [bruno.herbelin@epfl.ch](mailto:bruno.herbelin@epfl.ch)) or the project authors. To verify the setup without lab transcripts, open `viewer/index.html` and click *Try fictional example*, run the synthetic cohort smoke test (`.venv/bin/python -m src.science.synthetic /tmp/fake && .venv/bin/python -m src.science.run --synthetic --fast --kg-dir /tmp/fake/kg --transcripts-dir /tmp/fake/transcriptions --out-dir /tmp/fake/out --local-dir /tmp/fake/local`), run `.venv/bin/python scripts/kg_smoke_test.py` after the AMR download below, or run `.venv-kggen/bin/python -m scripts.run_kggen` on its built-in dialogue.

## Run the local LLM KG pipeline

`--kg-llm` runs resumable block extraction (caching raw graphs in `data/processed/knowledge_graph_llm/`) and automatically runs canonicalization into `data/processed/knowledge_graph_llm_canonical/`. Cleanup can be re-run standalone in seconds via `--canonicalize` without calling the LLM again.

```bash
# Single participant
.venv/bin/python -m src.pipeline.run --kg-llm --vm VM05

# Full cohort (resumable; pass --overwrite to regenerate)
.venv/bin/python -m src.pipeline.run --kg-llm

# Re-run cleanup standalone after editing normalization rules
.venv/bin/python -m src.pipeline.run --canonicalize
```

## Text2AMR2FRED baseline and KGGen

**Text2AMR2FRED** (existing lab baseline; one-time AMR parser download):

```bash
AMR_DATA_DIR="$(.venv/bin/python -c 'from pathlib import Path; import amrlib; print(Path(amrlib.__file__).resolve().parent / "data")')"
mkdir -p "$AMR_DATA_DIR"
curl -fL https://github.com/bjascob/amrlib-models/releases/download/parse_xfm_bart_base-v0_1_0/model_parse_xfm_bart_base-v0_1_0.tar.gz \
  | tar -xz -C "$AMR_DATA_DIR"
ln -sfn model_parse_xfm_bart_base-v0_1_0 "$AMR_DATA_DIR/model_stog"

.venv/bin/python -m src.pipeline.run --sentiment --kg --opinions
```

**KGGen** (evaluated off-the-shelf local extractor in `scripts/run_kggen.py`): runs in an isolated `.venv-kggen` environment from `requirements-kggen.txt` so DSPy/LiteLLM versions stay decoupled from `.venv`.

```bash
python3.12 -m venv .venv-kggen
.venv-kggen/bin/python -m pip install -r requirements-kggen.txt
.venv-kggen/bin/python -m nltk.downloader -d .venv-kggen/nltk_data punkt punkt_tab

# Built-in synthetic dialogue smoke test (no lab data needed)
.venv-kggen/bin/python -m scripts.run_kggen

# Full cohort (resumable; pass --vm VM05 VM18 to restrict to specific participants)
.venv-kggen/bin/python -m scripts.run_kggen --batch
```

## Evaluation and downstream analysis

Analysis tables, summaries, and figures are written under `data/results/`. Keep exports with per-interview rows, such as `kg_benchmark_per_interview.csv` and `interview_features.csv`, with your local data.

```bash
# Table I: 4-way full-cohort extraction benchmark (+ optional --reviews-dir) -> data/results/benchmark/
.venv/bin/python -m src.analysis.kg_benchmark \
  --system amr:data/processed/knowledge_graph \
  --system kggen:data/processed/knowledge_graph_kggen \
  --system llm_raw:data/processed/knowledge_graph_llm \
  --system llm_clean:data/processed/knowledge_graph_llm_canonical

# Fig. 1: embedding threshold sweep and antonym-guard audit -> data/results/ablation/
.venv/bin/python -m src.analysis.canonicalize_ablation

# Figs. 2-3: polarity-aware theme breakdown and causal map -> data/results/lnco_insights/
.venv/bin/python -m src.analysis.lnco_insights

# Fig. 4: session-order plot -> data/results/science/figures/fig7_session_order.png
.venv/bin/python -m src.science.run

# Supplementary analyses, including the affective and physical discomfort split. Run after src.science.run.
.venv/bin/python -m src.science.neuro

# Appendix Fig. 5: KGGen and LLM-clean comparison -> data/results/kggen_diagnostic/kggen_quality_and_constructs.png
.venv/bin/python -m src.analysis.kggen_diagnostic

# Appendix Fig. 6: equal-dimension AMR vs LLM classification and clustering -> data/results/downstream_benchmark/
.venv/bin/python -m src.analysis.downstream_benchmark

# Appendix Fig. 7: paired contrasts and PCA clusters on cleaned LLM KGs -> data/results/llm_kg/
.venv/bin/python -m src.analysis.llm_kg_analysis \
  --input-dir data/processed/knowledge_graph_llm_canonical
```

For Figure 5, run the diagnostic after generating KGGen and canonicalized LLM graphs for the same cohort. It uses the saved graphs and writes the PNG, `kggen_construct_comparison.csv`, and `kggen_diagnostic_summary.json` to the same output directory.

## KG viewer

The viewer runs offline in your browser (`connect-src 'none'`). Open `viewer/index.html` directly, or run this command from the project root on macOS.

```bash
open viewer/index.html
```

https://github.com/user-attachments/assets/7c761f40-3301-437c-8ae0-29b689c39cc6

*Demo of the offline viewer using the built-in fictional VR meditation session.*

Open or drag and drop a `.llm-kg.json` or `.kggen.json` file, or click **Try fictional example**. Pan and zoom the graph, or combine the polarity, causal, node, and text filters to find relations.

### Review relations

Select a relation and inspect its supporting quotes and timestamps. Choose a status from the **Review** dropdown or use the keyboard shortcuts. Press `↑` or `↓` to move to the previous or next visible relation.

| Status | Meaning | Shortcut |
| --- | --- | --- |
| **Unreviewed** | The relation is awaiting a review. | `0` clears its current review. |
| **Supported** | The available evidence supports the relation as written. | `1` |
| **Needs fix** | The evidence supports the main idea, and the relation needs a correction to its wording, speaker, or polarity. | `2` |
| **Unsupported** | The evidence contradicts the relation or provides insufficient support. | `3` |

A negated relation can be **Supported** when the quotation backs the denial.

Use **Export review (.json)** to save your decisions for `kg_benchmark.py --reviews-dir`. Open the same graph and click **Load review (.json)** to resume a review.

## Repository structure

- `src/pipeline/run.py`: unified CLI for LLM extraction (`--kg-llm`, `--canonicalize`) and upstream stages
- `src/text/llm_knowledge_graph.py`: local-LLM block extractor, Pydantic schema, and verbatim quote verifier
- `src/text/kg_canonicalize.py`: negation folding, WordNet cleanup, antonym-guarded embedding clustering, and edge deduplication
- `src/analysis/kg_benchmark.py`: multi-extractor intrinsic benchmark and manual review tally
- `src/analysis/canonicalize_ablation.py`: encoder, cosine-threshold, and antonym-guard ablation on cached raw graphs
- `src/analysis/lnco_insights.py`: cohort stimulus-to-experience causal map and polarity-aware theme comparison against AMR
- `src/analysis/kggen_diagnostic.py`: full-cohort `KGGen` vs guarded LLM interviewer-bleed and construct-inflation diagnostic
- `src/analysis/downstream_benchmark.py`: grouped-CV Logistic Regression and clustering stability comparing `Text2AMR2FRED` vs LLM KGs
- `src/analysis/llm_kg_analysis.py`: paired Sync/Async, trial-order, crossover, and PCA/K-Means analysis on cleaned LLM graphs
- `src/science/`: participant-level Study 4 statistical suite (`run.py`, `neuro.py`, `experiments.py`, `lexicon.py`, `stats.py`, `figures.py`, `synthetic.py`) with a built-in output privacy guard
- `src/text/{knowledge_graph,opinions,sentiment,senticnet_kb}.py`, `src/analysis/*`: upstream baseline pipeline
- `scripts/run_kggen.py`: local `KGGen` runner with a loopback-only socket guard
- `viewer/index.html`: offline interactive KG viewer and manual grading interface
- `configs/config.example.json`: model-agnostic template config
- `report/`: 4-page CS-433 LaTeX source (`main.tex`), compiled PDF (`main.pdf`), bibliography, and figures
