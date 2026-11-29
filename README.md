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

Generation and evaluation accept `--sample_limit`, `--example_ids`, and `--seed`. Each writes a `run_manifest.json` beside its outputs with the selected IDs and non-secret configuration. Use the same sample selection options for generation and evaluation. Additional configuration fields for source scope, edit model, retrieval, prompts, and evaluator are recorded for the planned research pipeline; the current benchmark runner still uses its existing context-based generation and evaluation behavior.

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

## Project Structure

```
FinLFQA/
├── run.py                  # Main inference script
├── evaluate.py             # Evaluation script
├── src/
│   ├── generation.py       # Separated and iterative generation logic
│   ├── llm_inference.py    # LLM inference backends (API + vLLM)
│   └── prompts.py          # Prompt templates
├── utils/
│   ├── api_utils.py        # Async OpenAI API utilities
│   ├── code_execution.py   # Code extraction and execution
│   ├── evaluate_utils.py   # Evaluation metrics and utilities
│   └── message_formatting.py  # Chat template formatting
├── run_gpt.sh              # Script for API-based inference
├── run_vllm.sh             # Script for vLLM-based inference
└── run_evaluate.sh         # Script for evaluation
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
