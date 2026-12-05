# Local-LLM knowledge graphs for VR meditation interviews

EPFL CS-433 Machine Learning Project 2 (ML for science), in collaboration with
the **Laboratory of Cognitive Neuroscience (LNCO)**.

Built on Bruno Herbelin's [`interview_analysis`](https://github.com/brunoherbelin/interview_analysis)
pipeline (MIT License). The original documentation is in [`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md).

The project compares a local LLM extractor, KGGen and the Text2AMR2FRED
baseline on interviews recorded after synchronous and asynchronous VR meditation.

## Start with KGGen on VM05

Run these commands from the project root after [setup](#setup-once) and with
Ollama running. The first command lists the interviews and block counts.
The second generates their graphs.

```bash
venv/kggen/bin/python -m scripts.run_kggen --lot --vm VM05 --plan
venv/kggen/bin/python -m scripts.run_kggen --lot --vm VM05
```

KGGen writes one `.kggen.json` per interview under
`data/processed/knowledge_graph_kggen/VM05/`. The results can be inspected in
the [local viewer](#open-and-demo-the-local-viewer).

## Setup once

Use **Python 3.11**. Run the setup and processing of real interviews within the
environment approved by the laboratory. Keep transcriptions, local settings,
generated graphs and review exports in private storage. Git ignores the data
directories used below and `configs/config.json`.

### Python environments

From a fresh checkout, create the project environment and KGGen's separate
environment. An existing environment can be reused.

```bash
git clone git@github.com:ze30/ml4s-lnco-llm-kg.git
cd ml4s-lnco-llm-kg

python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -f configs/config.json || cp configs/config.example.json configs/config.json

python3.11 -m venv venv/kggen
venv/kggen/bin/python -m pip install -r requirements-kggen.txt
venv/kggen/bin/python -m nltk.downloader -d venv/kggen/nltk_data punkt punkt_tab
```

For the main pipeline, `conda env create -f environment.yml` is an alternative to
`.venv`. After activating that environment, use `python` in place of
`.venv/bin/python` in the main-pipeline commands.

### Ollama and Qwen

Install [Ollama](https://ollama.com/). If a local server is already running,
reuse it. Otherwise, start it in a dedicated terminal.

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

In another terminal, download the model once and run the fictional KGGen example.
The result is printed as JSON. The default endpoint for both workflows is the
local Ollama API on port `11434`. The main pipeline reads its endpoint and model
from `configs/config.json`.

```bash
ollama pull qwen2.5:7b
venv/kggen/bin/python -m scripts.run_kggen
```

### Input transcriptions

Place the participant folders from `LNCO_MeditationOBE_transcriptions.zip`
directly under `data/processed/transcriptions/`. Keep the two per-speaker files
for each recording together with their original filenames.

```text
data/processed/transcriptions/VM05/
  VM05-1-Sync.WAV.SPEAKER_00.transcription.json
  VM05-1-Sync.WAV.SPEAKER_01.transcription.json
  VM05-2-Async.wav.SPEAKER_00.transcription.json
  VM05-2-Async.wav.SPEAKER_01.transcription.json
```

`VM05` selects a participant folder. A recording filter uses the WAV filename
embedded in the JSON filename. Both extractors in this workflow use the supplied
speaker-separated transcripts as their input.

## Run the LNCO extractor

```bash
# All interviews in VM05
.venv/bin/python -m src.pipeline.run --kg-llm --vm VM05

# One interview in VM05
.venv/bin/python -m src.pipeline.run --kg-llm --vm VM05 --interview VM05-1-Sync.WAV

# All participant folders
.venv/bin/python -m src.pipeline.run --kg-llm
```

Results go to `data/processed/knowledge_graph_llm/<VM>/<recording>.llm-kg.json`.
Each relationship includes the exact participant quotes, source segment IDs and
timestamps. The pipeline groups consecutive participant segments into blocks and
uses the interviewer turn to provide context. The existing role heuristic treats
the first labelled speaker as the interviewer and the most talkative remaining
speaker as the participant.

## Run KGGen for one interview or the full dataset

The [VM05 commands](#start-with-kggen-on-vm05) process both recordings in that folder.
Use the recording filter for a single graph, or omit the participant filter for
the full dataset.

```bash
venv/kggen/bin/python -m scripts.run_kggen --lot --vm VM05 --entretien VM05-1-Sync.WAV
venv/kggen/bin/python -m scripts.run_kggen --lot
```

KGGen uses the same block boundaries as the LNCO extractor. Its
`.kggen.json` files contain graph relations, block timestamps and the IDs of the
segments supplied to each block.

## Compare KGGen with selected LNCO relations

Generate the LNCO graph first. The example uses the one-based relation numbers
from the VM05 pilot. The script finds their blocks in the original transcriptions
and groups the results under `comparaisons`. Add `--plan` to inspect the matched
blocks before inference.

```bash
venv/kggen/bin/python -m scripts.run_kggen \
  --graphe data/processed/knowledge_graph_llm/VM05/VM05-1-Sync.WAV.llm-kg.json \
  --relations 1 3 19 \
  > data/processed/knowledge_graph_llm/VM05/VM05-comparaison-kggen.json
```

Use `--transcriptions` to point to the per-speaker folder when it is outside the
standard layout. For a standalone exchange, pass `--dialogue path/to/dialogue.json`
with string fields `question` and `reponse`.

## Run Text2AMR2FRED and the downstream analysis

Install the AMR parser into the main Python environment once. The last command
prepares the tokenizer cache using a fictional sentence.
[AMR model release](https://github.com/bjascob/amrlib-models/releases/tag/parse_xfm_bart_base-v0_1_0)

```bash
AMR_DATA_DIR="$(.venv/bin/python -c 'from pathlib import Path; import amrlib; print(Path(amrlib.__file__).resolve().parent / "data")')"
mkdir -p "$AMR_DATA_DIR"
curl -fL https://github.com/bjascob/amrlib-models/releases/download/parse_xfm_bart_base-v0_1_0/model_parse_xfm_bart_base-v0_1_0.tar.gz \
  | tar -xz -C "$AMR_DATA_DIR"
ln -sfn model_parse_xfm_bart_base-v0_1_0 "$AMR_DATA_DIR/model_stog"
.venv/bin/python -c 'import amrlib; amrlib.load_stog_model().parse_sents(["The participant described a fictional session."])'
```

```bash
# Baseline for VM05, with all participants available when --vm is omitted
.venv/bin/python -m src.pipeline.run --kg --vm VM05

# Sentiment and topics over the available transcripts
.venv/bin/python -m src.pipeline.run --sentiment
.venv/bin/python -m src.pipeline.run --topics

# Opinion analysis after producing the baseline graphs and sentiment results
.venv/bin/python -m src.pipeline.run --opinions
```

The baseline writes RDF Turtle graphs and JSON statistics under
`data/processed/knowledge_graph/`. The opinion stage consumes the baseline
Turtle graphs and sentiment results. The [upstream documentation](docs/UPSTREAM_README.md)
covers downstream model resources, statistical scripts and the raw-audio workflow.

## Open and demo the local viewer

From the project root on macOS, open the viewer in your default browser.

```bash
open viewer/index.html
```

You can also open [`viewer/index.html`](viewer/index.html) from your file manager.
The viewer runs offline in the browser and uses graphs that have already been
generated or its built-in example.

### Demonstrate the viewer

1. Click **Essayer un exemple fictif**. Use this example for a public demo.
2. Select a row in **Relations**. The corresponding link is highlighted in
   **Vue d’ensemble**. The detail shows its subject, predicate and object, with
   the excerpts and timestamps under **Citations et horodatages**.
3. Open **Structure du JSON LNCO** to show the file format. Open **JSON chargé**
   to show the exact data behind the graph.

### Load and review your own output

1. Use the file picker to open a `.llm-kg.json` from
   `data/processed/knowledge_graph_llm/<VM>/` or a `.kggen.json` from
   `data/processed/knowledge_graph_kggen/<VM>/`.
2. Use **Rechercher** to narrow the relations. Select a relation to review it.
   Under **Relecture**, choose **Étayée**, **À corriger** or **Non étayée**, then
   use **Enregistrer la relecture (.json)** to save your decisions.
3. In a KGGen batch graph, **JSON chargé** shows the `blocs` field with
   relationships, timestamps and source segment IDs. In a comparison file, the
   `comparaisons` field shows the LNCO references beside the KGGen results.

## Workflow

Work on feature branches (`git checkout -b feat/<name>`) and merge into `main`
via pull requests.
