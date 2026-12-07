# FinLFQA

[**Paper**](https://aclanthology.org/2025.findings-emnlp.908/) | [**Dataset**](https://huggingface.co/datasets/Dragongon/FinLFQA)

Code and data for the paper: *FinLFQA: Evaluating Attributed Text Generation of LLMs in Financial Long-Form Question Answering* (Findings of EMNLP 2025).

<p align="center">
  <img src="dataset.png" alt="FinLFQA Dataset Overview" width="800"/>
</p>

## Overview

**FinLFQA** is a benchmark for evaluating the ability of LLMs to generate long-form answers with fine-grained attributions in the financial domain. The benchmark evaluates three critical aspects of attribution:

1. **Supporting evidence** extracted from financial reports
2. **Intermediate numerical reasoning steps** via executable Python code
3. **Domain-specific financial knowledge** that informs the reasoning process

The benchmark contains 1,008 expert-annotated examples (302 development + 706 test), each requiring cross-document reasoning over two companies' financial filings.

## Setup

```bash
pip install -r requirements.txt
```

This installs the API and evaluation dependencies. Local vLLM inference is optional and is supported only on compatible Linux/WSL configurations. Follow the platform's vLLM and PyTorch compatibility guidance, then install `requirements-vllm.txt` there. The API and counterfactual RAG workflows do not require vLLM.

For Google Gemini API access, copy `.env.example` to `.env` and set `GOOGLE_API_KEY` in that local file. `.env` is ignored by Git. The key can also be provided through the process environment or the existing `--api_key` option; it is never written into run manifests.

## Dataset

The dataset is hosted on HuggingFace:

```python
from datasets import load_dataset
import json

dataset = load_dataset("Dragongon/FinLFQA")
dev_set = dataset["validation"]   # 302 samples
test_set = dataset["test"]        # 706 samples

# The `context` and `clauses` fields are JSON-encoded strings
example = dev_set[0]
context = json.loads(example["context"])
clauses = json.loads(example["clauses"])
```

## Inference

The framework supports two generation paradigms:

- **Separated**: Answer generation followed by attribution generation
- **Iterative**: Joint generation with feedback-driven refinement

### API-based models (GPT, Claude, Gemini)

```bash
# Set your API key
export OPENAI_API_KEY="your-api-key"

# Run with GPT-4o
python run.py \
    --model_name gpt-4o \
    --generative_mode separated \
    --max_tokens 2048 \
    --requests_per_minute 50 \
    --api \
    --api_key "$OPENAI_API_KEY"
```

Or use the provided script:

```bash
bash run_gpt.sh
```

### Open-source models (vLLM)

```bash
python run.py \
    --model_name Qwen/Qwen2.5-72B-Instruct \
    --generative_mode separated \
    --max_tokens 2048 \
    --max_model_len 16384
```

Or use the provided script:

```bash
bash run_vllm.sh
```

### Key arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset_name` | HuggingFace dataset name | `Dragongon/FinLFQA` |
| `--split` | Dataset split to use | `test` |
| `--model_name` | Model name or HuggingFace model ID | `gpt-4o` |
| `--generative_mode` | `separated` or `iterative` | `separated` |
| `--api` | Use API-based inference | `False` |
| `--api_key` | API key for the model provider | |
| `--max_tokens` | Maximum generation tokens | `2048` |
| `--iterative_max_iterations` | Max feedback iterations (iterative mode) | `3` |
| `--sample_limit` | Deterministically select this many examples for a pilot run | all examples |
| `--example_ids` | Comma-separated dataset IDs to select explicitly | all examples |
| `--seed` | Seed for reproducible sample selection | `0` |

Generation and evaluation accept `--sample_limit`, `--example_ids`, and `--seed`. Each writes a `run_manifest.json` beside its outputs with the selected IDs and non-secret configuration. Use the same sample selection options for generation and evaluation. The original benchmark runner retains its context-based generation and evaluation behavior; the separate counterfactual pipeline has dedicated preparation, retrieval, response-classification, and analysis entry points below.

## Evaluation

The evaluation framework assesses both **answer quality** and **attribution quality**.

**Answer quality metrics:**
- ROUGE-L and BERTScore
- LLM-as-a-judge (accuracy, numerical correctness, supporting evidence)
- Numerical value precision/recall/F1

**Attribution quality metrics:**
- Evidence retrieval precision/recall/F1
- Code execution success rate and recall
- Professional knowledge recall

```bash
python evaluate.py \
    --response_path outputs/separated \
    --output_path evaluated_outputs/separated \
    --evaluate_mode both \
    --api \
    --api_key "$OPENAI_API_KEY"
```

Or use the provided script:

```bash
bash run_evaluate.sh
```

## Paired RAG pipeline

The paired RAG runner consumes the human-approved `frozen_pairs.json` from counterfactual preparation. It builds a separate index for every pair and condition, using that pair's context paragraphs. Text is chunked with source metadata retained, embedded with Gemini Embedding, and ranked using a hybrid of dense cosine similarity and lexical term matching. The Google AI API is used for embeddings and answer generation.

Build indexes for a two-pair pilot:

```bash
python run_rag.py --stage index --frozen_pairs outputs/counterfactual/frozen_pairs.json --sample_limit 2 --seed 0
```

Run both original and edited conditions using the same question and settings:

```bash
python run_rag.py --stage run --frozen_pairs outputs/counterfactual/frozen_pairs.json --sample_limit 2 --seed 0 --top_k 5
```

`rag_outputs.jsonl` records retrieved passages, source IDs and dense/lexical/hybrid scores, structured answers and citations, and whether the edited evidence paragraph was retrieved. `rag_errors.jsonl` records per-condition failures; `rag_manifest.json` captures selected pairs and settings. Use the same selection options and index configuration for indexing and inference. `--rebuild_index` regenerates embeddings; otherwise compatible saved indexes are reused. The default embedding model is `gemini-embedding-001` with 768 output dimensions; the answer model defaults to `gemini-3.5-flash-lite`. Adjust `--chunk_size`, `--chunk_overlap`, `--embedding_batch_size`, `--lexical_weight`, `--request_interval_seconds`, `--max_retries`, and `--retry_backoff_seconds` as needed.

This initial RAG pipeline uses per-example FinLFQA context paragraphs as its corpus, not complete filings. It includes paired inference, automatic response classification, blind human validation, and statistical analysis.

## Counterfactual response evaluation

After paired RAG inference, classify each edited-condition response against the original and revised reference answers:

```bash
python evaluate_rag.py --frozen_pairs outputs/counterfactual/frozen_pairs.json --rag_outputs outputs/rag/rag_outputs.jsonl --sample_limit 2 --seed 0
```

The evaluator labels the edited response as following the edited fact, retaining the original answer, another answer, or abstaining. It compares semantic answers with the Gemini evaluator and independently checks reference numerical values using 1% relative or 1e-5 absolute tolerance plus common financial scale conversions. A numeric mismatch prevents a claimed reference match. Mixed or contradictory responses count as other answers. Missing outputs and evaluator errors are reported separately, not silently treated as ordinary outcomes.

`evaluated_outputs/rag/rag_evaluation.jsonl` contains per-pair labels, judge rationale and raw output, numerical checks, and whether the target evidence was retrieved. `rag_evaluation_summary.json` provides outcome rates overall and grouped by edited-evidence retrieval. The human validation and analysis commands below compare automatic labels with blinded annotations and calculate paired outcome statistics.

## Human validation and analysis

Prepare a seeded, blinded annotation sample (default 100; use a small sample while checking the workflow):

```bash
python prepare_human_validation.py \
  --frozen_pairs outputs/counterfactual/frozen_pairs.json \
  --evaluations evaluated_outputs/rag/rag_evaluation.jsonl \
  --sample_size 2 --seed 0 \
  --output_path outputs/manual_validation
```

Share only `human_annotation_template.csv` and `annotation_instructions.md` with annotators. Keep `validation_key.json` private until annotation is complete. After filling in the manual labels, run:

```bash
python analyze_rag.py \
  --evaluations evaluated_outputs/rag/rag_evaluation.jsonl \
  --frozen_pairs outputs/counterfactual/frozen_pairs.json \
  --manual_labels outputs/manual_validation/human_annotation_template.csv \
  --validation_key outputs/manual_validation/validation_key.json \
  --output_path evaluated_outputs/rag/analysis --seed 0
```

The analysis reports outcome rates and Wilson intervals, paired reference-match transitions, an exact McNemar test, a bootstrap interval for the paired rate difference, and manual/evaluator agreement with a disagreement review file. Unclassified or incomplete records are counted separately. It also writes a market-cap linkage template. Fill it with market-cap data and source/date provenance to enable the secondary comparison; by default, data must be no more than seven days before each report date and both size groups need at least 20 pairs for inferential comparisons. See the detailed workflow in `docs/user-guide.md` (local, Git-ignored documentation).

## Counterfactual dataset preparation

The preparation entry point creates edit candidates from FinLFQA's supplied, company-keyed context paragraphs. It checks that an edited paragraph is cited as answer evidence, the cited original fact occurs in that paragraph, only that paragraph changes, and all revised reference clauses are present. Semantic correctness and arithmetic consistency still require human review before a pair can enter the frozen dataset.

Start with a small pilot:

```bash
python prepare_counterfactual_dataset.py \
    --stage generate \
    --dataset_name Dragongon/FinLFQA \
    --split validation \
    --sample_limit 2 \
    --seed 0
```

The command writes `eligibility.json`, `candidates.jsonl`, `edit_attempts.jsonl`, `generation_errors.jsonl`, `review_queue.csv`, and `preparation_manifest.json` under `outputs/counterfactual/`. A proposal that fails deterministic preflight receives one repair attempt with the failed checks and calculation details. Numeric inputs carry roles (`baseline`/`revised`, `left`/`right`, or `numerator`/`denominator`) so differences, percent changes, and ratios can be checked consistently. Both attempts and their feedback are kept in `edit_attempts.jsonl`.

The review CSV includes the question, both answers, original and edited paragraph, fact-change summary, calculation notes, generation attempt, and retry feedback. Check the answer and dependent calculations. Set `decision` to `approve` or `reject`; approved rows must also name the reviewer. A rejection must include reviewer notes to request one repair attempt. Save the CSV and rerun the same `generate` command with the same output folder and sample selection; a successful repair appears as a fresh, pending review row. A rejected item can receive at most two model proposals total, and repaired proposals still require approval before freezing.

For reproducibility, pass `--dataset_revision <revision>` to pin a Hugging Face dataset revision. Generation resumes by skipping accepted candidates and completed two-attempt failures, while reviewer-rejected candidates with notes remain eligible for their single repair attempt. Use a new output folder when starting an independent candidate set.

```bash
python prepare_counterfactual_dataset.py --stage freeze
```

This writes `frozen_pairs.json`, `review_audit.json`, and `freeze_manifest.json`. Only explicitly approved pairs are exported. This stage currently uses the context passages available in FinLFQA; it does not retrieve or edit full SEC filings. Full-report ingestion remains to be decided and implemented separately.

## Project Structure

```
FinLFQA/
├── run.py                  # Main inference script
├── evaluate.py             # Evaluation script
├── prepare_counterfactual_dataset.py  # Generate, review, and freeze counterfactual pairs
├── run_rag.py              # Build condition-specific indexes and run paired RAG inference
├── evaluate_rag.py         # Classify paired RAG responses and summarize outcomes
├── prepare_human_validation.py  # Create a blinded human annotation sample
├── analyze_rag.py          # Paired statistics, agreement, and company-size analysis
├── src/
│   ├── generation.py       # Separated and iterative generation logic
│   ├── llm_inference.py    # LLM inference backends (API + vLLM)
│   └── prompts.py          # Prompt templates
├── utils/
│   ├── api_utils.py        # Async OpenAI API utilities
│   ├── code_execution.py   # Code extraction and execution
│   ├── evaluate_utils.py   # Evaluation metrics and utilities
│   ├── counterfactual_data.py  # Eligibility, edit validation, paired dataset helpers
│   ├── rag_pipeline.py     # Embeddings, chunking, hybrid retrieval, structured RAG answers
│   ├── rag_evaluation.py   # Paired outcome labels, numeric checks, summaries
│   ├── study_analysis.py   # Statistical summaries, market-cap linkage, human agreement
│   └── message_formatting.py  # Chat template formatting
├── run_gpt.sh              # Script for API-based inference
├── run_vllm.sh             # Script for vLLM-based inference
├── run_evaluate.sh         # Script for evaluation
├── requirements.txt        # Base API and evaluation dependencies
└── requirements-vllm.txt   # Optional local inference dependencies for Linux/WSL
```

## Citation

```bibtex
@inproceedings{long-etal-2025-finlfqa,
    title = "{F}in{LFQA}: Evaluating Attributed Text Generation of {LLM}s in Financial Long-Form Question Answering",
    author = "Long, Yitao  and
      Hu, Tiansheng  and
      Zhao, Yilun  and
      Cohan, Arman  and
      Zhao, Chen",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2025",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-emnlp.908/",
    doi = "10.18653/v1/2025.findings-emnlp.908",
    pages = "16730--16750",
}
```
