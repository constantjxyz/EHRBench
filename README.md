# EHRBench (EHR-LLM-KB Clinical Decision Benchmark)

**EHRBench** is a code repo for **constructing** and **evaluating** an EHR-grounded benchmark for large language model (LLM)-based **clinical decision making (CDM)**.

EHRBench is designed to be both **scalable** and **reliable**. It uses an **EHR → LLM → knowledge base (KB)** interaction pipeline that:

- converts encounter-level, structured EHR trajectories into **structured QA templates**;
- **deterministically instantiates** templates into QA items (including controlled variants);
- applies **KB-based verification and enrichment** to reduce hallucinated or ambiguous clinical relations.

Using this pipeline, the benchmark contains **960,067** QA items spanning three core inference-required CDM tasks:
- **Diagnosis** (in-encounter diagnosis completion)
- **Treatment** (in-encounter treatment selection)
- **Prognosis** (next-encounter outcome prediction)

The toolkit supports:
- template generation (relation extraction → KB verification/enrichment → template completion/filtering)
- MCQ generation (4/5/6-choice) + MCQ evaluation
- open-ended QA generation + open-ended evaluation (ROUGE / optional BERTScore)

---

## Figures

> GitHub may not render PDFs inline in all views. If the previews below do not display, click the links to open the PDFs.

### Figure 1: EHRBench Overview
[Open `assets/figure1.pdf`](assets/figure1.pdf)

<embed src="assets/figure1.pdf" type="application/pdf" width="100%" height="600px" />

### Figure 2: End-to-end Construction Pipeline
[Open `assets/figure2.pdf`](assets/figure2.pdf)

<embed src="assets/figure2.pdf" type="application/pdf" width="100%" height="600px" />

nstruction pipeline (preprocess → template generation with EHR-LLM-KB → QA instantiation)

---

## Important: data in this GitHub repo

This GitHub repository only includes a **demo dataset** for quick testing:

- `demo_qa_dataset/` contains **demo QA files**
- **each JSONL/CSV file contains 10 QA items** (10 lines / rows)

The **full dataset** is hosted on Google Drive:
- https://drive.google.com/file/d/1CxI7XIfRyyOdZOAMMQNmvL7CXLoe1l2o/view?usp=sharing

---

## Repository structure (high level)

### Entry scripts
- `run_template_gen_pipeline.py`  
  End-to-end pipeline to generate templates (requires EHR files + KB resources such as UMLS/SemMedDB).

- `run_mcq_qa_gen_pipeline.py`  
  Generate MCQ questions (4/5/6-choice) from templates / base QAs.

- `run_open_qa_gen_pipeline.py`  
  Generate open-ended QA (answer + reason) from templates.

- `run_mcq_qa_test.py`  
  Evaluate MCQ QA with a local HuggingFace model.

- `run_azure_mcq_qa_test.py`  
  Evaluate MCQ QA with Azure OpenAI deployments.

- `run_open_qa_test.py`  
  Evaluate open-ended QA (ROUGE + optional BERTScore).

### Key folders
- `config/`  
  Configuration templates (paths, decoding parameters, run ranges).  
  Most scripts accept CLI flags, while this folder provides convenient Python config modules to keep settings centralized.

- `llm/`  
  LLM backends (local HF Transformers client, Azure client, base abstractions).

- `prompting/`  
  Prompts and runner utilities for template/QA generation and evaluation.

- `utils/`  
  Parsers, dataloaders, KB helpers (e.g., UMLS/SemMedDB utilities), and evaluation code.

- `demo_qa_dataset/`  
  Pre-generated **demo** QA files (JSONL/CSV) for quick testing.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Notes:
- `requirements.txt` may pin `torch`. If your environment (CPU vs CUDA) differs, install a compatible `torch` build first, then install the remaining requirements.

---

## Quick start: evaluate the demo dataset (local HuggingFace)

1) Prepare a local model path (the HF client typically uses `local_files_only=True`, so the weights must already exist on disk).

2) Run MCQ evaluation on a demo file (example: MIMIC-IV / diagnosis / 4-choice):

```bash
python run_mcq_qa_test.py   --task diagnosis   --qa_file demo_qa_dataset/mimic-iv/diagnosis/4choice/version1.jsonl   --model_path /PATH/TO/LOCAL/HF_MODEL   --result_dir results   --prefix demo_mimiciv_dx_4c   --start 0 --end 20
```

Outputs will be saved under `results/<prefix>/` (e.g., `summary.json`, `question_result.csv`, `detail.jsonl`).

---

## Quick start: evaluate the demo dataset (Azure)

1) Set environment variables (recommended):

```bash
export AZURE_OPENAI_ENDPOINT="..."
export AZURE_OPENAI_API_KEY="..."
export AZURE_OPENAI_API_VERSION="..."
export AZURE_OPENAI_DEPLOYMENT="..."
```

2) Run:

```bash
python run_azure_mcq_qa_test.py   --task diagnosis   --qa_file demo_qa_dataset/mimic-iv/diagnosis/4choice/version1.jsonl   --result_dir results   --prefix demo_azure_mimiciv_dx_4c   --start 0 --end 20
```

---

## Demo dataset layout

`demo_qa_dataset/<dataset>/<task>/<question_type>/version{v}.{jsonl|csv}`

- `<dataset>`: `mimic-iii`, `mimic-iv`, `promote`
- `<task>`: `diagnosis`, `treatment`, `prognosis`
- `<question_type>`: `4choice`, `5choice`, `6choice`, `open`
- `version{v}`: deterministic variants (paraphrase + choice permutation for MCQ)

---

## Reproducing the benchmark construction (from raw EHR + KB resources)

Template generation and full benchmark construction require access to:
- preprocessed encounter-level EHR events
- KB resources (e.g., UMLS concept linking, SemMedDB evidence) and any local indices/files your configuration expects

Start from the configuration files in `config/` and run:

```bash
python run_template_gen_pipeline.py
```

Then generate QA items from templates:

```bash
python run_mcq_qa_gen_pipeline.py
python run_open_qa_gen_pipeline.py
```

---
