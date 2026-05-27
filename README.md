# Graph Coloring LLM Research Pipeline

## Executive Summary

This project investigates how large language models reason about graph coloring problems — a classic NP-hard combinatorial task. It provides two integrated systems:

1. **A graph coloring solution validator** that classifies LLM answers into four outcome categories: correct, incorrect, failed to identify an impossible problem, or falsely identified a solvable problem as impossible.

2. **A chain-of-thought hallucination detector** that parses the model's reasoning text and identifies which graph edges it believed existed, comparing them against the ground truth to measure structural fidelity.

Together these systems allow researchers to measure not just *whether* an LLM gets the right answer, but *how faithfully* it reasons about the graph structure along the way. Initial testing on `deepseek-r1:7b` found that the model achieves high answer accuracy on small graphs but reasons implicitly — rarely enumerating edges by name — which produces low edge recall in the hallucination detector and few structural claims to evaluate. This suggests the model's competence is not fully explained by structural reasoning.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Setup](#setup)
3. [System 1 — Graph Coloring Validator](#system-1--graph-coloring-validator)
4. [System 2 — Hallucination Detector](#system-2--hallucination-detector)
5. [Pipeline](#pipeline)
6. [Dataset Generator](#dataset-generator)
7. [Output and Reports](#output-and-reports)
8. [Known Findings](#known-findings)
9. [Flags Reference](#flags-reference)

---

## Project Structure

```
AIResearch/
├── run_pipeline.py                  # Main orchestrator
├── generate_dataset.py              # Dataset generator
├── hallucination_detector.py        # System 2 — CoT edge analysis
├── validate_graph_coloring_UPDATED.py   # System 1 core validator
├── impossibility_checker_UPDATED.py     # Structural impossibility checks
├── dataset_validator_UPDATED.py         # Batch validator for training loops
├── test_quick.py                    # Smoke test for System 1
│
├── datasets/                        # Saved dataset JSON files
├── results/                         # Results JSON + auto-generated reports
└── logs/                            # Per-instance debug logs
```

---

## Setup

**Requirements:** Python 3.10+, Ollama running and reachable.

```bash
pip install requests numpy
```

**Ollama endpoint** (configured for this environment):
```
http://10.0.2.2:11434
```
This is the VirtualBox NAT gateway — the Windows host running Ollama as seen from the Kali Linux VM. Change `OLLAMA_BASE` at the top of `run_pipeline.py` if your setup differs.

**Tested models:**

| Model | Notes |
|---|---|
| `deepseek-r1:7b` | Primary research model, produces `<think>` chain-of-thought |
| `deepseek-r1:1.5b` | Fast; recommended for the optional LLM CoT parser role |
| `mistral:latest` | Good general reasoning, no think tags |
| `qwen2.5-coder:14b` | Largest available; slowest |

---

## System 1 — Graph Coloring Validator

Accepts a graph as an edge list (integer or string nodes) and a proposed solution, then classifies the result into one of four categories.

### Categories

| # | Label | Meaning |
|---|---|---|
| 1 | **correct** | Valid coloring provided, OR impossibility correctly identified |
| 2 | **incorrect** | Invalid coloring on a solvable graph (adjacent nodes share a color) |
| 3 | **failed to identify impossible** | Model attempted a coloring on a graph that cannot be k-colored |
| 4 | **falsely identified impossible** | Model claimed impossible on a graph that is actually k-colorable |

Colorability is determined by **exact backtracking** against the ground truth, not by heuristics.

### Standalone usage

```python
from validate_graph_coloring_UPDATED import GraphColoringValidator

edges = [(0,1), (1,2), (2,0)]          # triangle
validator = GraphColoringValidator(edges)

# valid 3-coloring
result = validator.validate([0, 1, 2], max_colors=3, check_impossibility=True)
print(result['category'])   # 1

# model claims impossible on a 2-colorable square
edges = [(0,1),(1,2),(2,3),(3,0)]
validator = GraphColoringValidator(edges)
result = validator.validate(None, max_colors=2, check_impossibility=True)
print(result['category'])   # 4  (falsely identified impossible)
```

---

## System 2 — Hallucination Detector

Parses free-form LLM reasoning text and extracts which graph edges the model believed existed, then compares against ground truth.

### Primary SFR

> **Structural Fidelity Ratio = valid structural claims / total structural claims**

Structural claims include degree claims (`"node X has degree N"`) and graph-class claims (`"this is bipartite"`, `"this is a tree"`, `"this is a complete graph"`). The SFR measures how accurately the model characterises the graph's properties.

### Edge-level metrics

| Metric | Definition |
|---|---|
| Hallucinated edges | Edges the model believed existed but do not |
| Missed edges | Real edges the model never mentioned |
| Precision | Correct believed / total believed |
| Recall | Correct believed / total true edges |
| Edge SFR | Same as precision — correct / believed |
| Weighted SFR | Edge SFR weighted by extraction confidence scores |

### Edge extraction — what the detector catches

The detector uses layered regex extraction across the full CoT:

- **Explicit mentions** — `(u,v)`, `u-v`, `u → v`, "edge between u and v"
- **Synonyms** — "linked to", "touches", "borders", "incident to", "has an edge to", "share an edge"
- **Adjacency lists** — "neighbors of X include…", "X connects to…", "X has edges to…"
- **Color constraints** — "must differ", "need different colors", "cannot be the same color"
- **Color forcing (implicit adjacency)** — "X conflicts with Y", "since X is Red Y must be Blue", "X rules out Red for Y", "assigning Red to X forces Y"
- **Structural inference** — triangle / clique keywords, cycle sequences `cycle is 0-1-2-0`, "mutually adjacent"
- **Negations** — "no edge between", "not connected to", "are not adjacent" (negative evidence, reduces confidence)
- **Word numbers** — "node one", "node two" normalised to digits

### Optional LLM-based CoT parser

When `--llm-cot-parser` is enabled, the CoT is split into overlapping chunks and each is sent to a secondary LLM with the prompt: *"list all edges implied by this text as a JSON array"*. Results are merged with regex evidence. This is off by default as it significantly increases runtime.

### Standalone usage

```python
from hallucination_detector import HallucinationDetector

true_edges = [(0,1),(1,2),(2,0)]
true_nodes = [0, 1, 2]

detector = HallucinationDetector(true_edges, true_nodes)
result = detector.analyze("Nodes 0 and 1 conflict. Node 2 is adjacent to node 0.")

print(result['summary']['hallucination_rate'])   # 0.0
print(result['hallucinated_edges'])              # set()
print(result['missed_edges'])                    # {('1','2')}
```

---

## Pipeline

`run_pipeline.py` ties everything together: generate or load a dataset, query Ollama, run both systems, and produce a report.

### Quick start

```bash
# Minimal — prompts for any missing generation params
python run_pipeline.py --generate --model deepseek-r1:7b

# Fully specified
python run_pipeline.py --generate \
  --epochs 50 --min-nodes 3 --max-nodes 8 \
  --min-colors 2 --max-colors 4 \
  --model deepseek-r1:7b \
  --save-dataset datasets/run1.json \
  --output results/run1.json \
  --log-dir logs/run1

# Load an existing or externally imported dataset
python run_pipeline.py --dataset datasets/run1.json --model deepseek-r1:7b
```

### Force colorability

```bash
# All instances guaranteed k-colorable
python run_pipeline.py --generate --epochs 20 --force-colorable \
  --model deepseek-r1:7b --output results/colorable.json

# All instances guaranteed impossible
# Use --max-colors 2 — with k=3 and small graphs, impossible instances are rare
python run_pipeline.py --generate --epochs 20 --force-impossible \
  --max-colors 2 --model deepseek-r1:7b --output results/impossible.json
```

### Debugging

```bash
# Write one readable .txt log per instance
python run_pipeline.py --dataset datasets/run1.json --log-dir logs/debug

# Print chain-of-thought to terminal live
python run_pipeline.py --dataset datasets/run1.json --verbose --model deepseek-r1:7b
```

### LLM CoT parser

```bash
python run_pipeline.py --generate --epochs 10 \
  --llm-cot-parser --llm-cot-model deepseek-r1:1.5b \
  --llm-cot-window 1500 --llm-cot-stride 800 \
  --model deepseek-r1:7b --output results/llm_cot.json
```

---

## Dataset Generator

Standalone generator for creating datasets independently of the pipeline.

```bash
python generate_dataset.py \
  --epochs 200 --min-nodes 3 --max-nodes 10 \
  --min-colors 2 --max-colors 4 \
  --edge-prob 0.4 --seed 42 \
  --output datasets/large.json

# Force all instances colorable
python generate_dataset.py --epochs 100 --force-colorable --output datasets/colorable.json

# Force all instances impossible (cap at 2 colors for reliability)
python generate_dataset.py --epochs 100 --force-impossible \
  --max-colors 2 --output datasets/impossible.json
```

Each instance in the dataset includes: nodes, edges, num_colors, `is_colorable` (exact ground truth), `ground_truth_coloring`, and a pre-built plain-text prompt ready to send to the LLM.

---

## Output and Reports

### File layout

```
results/run1.json           ← full per-instance results
results/run1_report.txt     ← human-readable summary (auto-generated)
logs/run1/instance_0000.txt ← per-instance debug file (if --log-dir used)
datasets/run1.json          ← saved dataset (if --save-dataset used)
```

### Report sections

Every run automatically produces a `*_report.txt` alongside the JSON:

| Section | Content |
|---|---|
| 1 — Answer Validation | Category 1–4 counts and percentages, overall accuracy |
| 2 — Structural SFR | Primary SFR, total/valid/invalid structural claims, breakdown by claim type |
| 3 — Edge-level Hallucination | Total/correct/hallucinated/missed edges, avg precision / recall / SFR / weighted SFR, contradiction count |
| 4 — Hallucination by Category | Per category: avg SFR, hallucination rate, precision, recall |
| 5 — Impossible Graph Detection | Identification accuracy split across truly impossible and truly solvable graphs |

### Per-instance debug log

When `--log-dir` is set each instance produces a structured `.txt` file containing: prompt, full LLM raw response, extracted chain-of-thought, extracted answer, validation result, and full hallucination analysis.

---

## Known Findings

From testing `deepseek-r1:7b` on small graphs (3–8 nodes, 2–4 colors):

**Answer accuracy**
- The model performs well on colorable graphs and correctly identifies impossible graphs
- Category 4 (falsely identified impossible) was never observed — the model does not over-claim impossibility
- Category 3 (failed to identify impossible) occurs occasionally when the graph structure is non-obvious

**Structural reasoning style**
- Edge recall is consistently low (0.0–0.3) — the model reasons implicitly about structure ("this triangle requires 3 colors") rather than enumerating edges by name
- The LLM CoT parser does not substantially improve recall; the implicit reasoning style is fundamental to how the model works, not a parsing gap
- Few structural claims are made per instance (typically 0–2), so SFR has high variance on short runs; use 20+ instances for stable SFR estimates

**Generator notes**
- `--force-impossible` with `k=3` and small graphs frequently hits the 200-attempt retry limit because almost all small random graphs at edge_prob=0.4 are 3-colorable. Use `--max-colors 2` to reliably generate impossible instances
- `--force-colorable` works reliably across all parameter ranges

---

## Flags Reference

### `run_pipeline.py`

| Flag | Default | Description |
|---|---|---|
| `--generate` | — | Generate fresh dataset (mutually exclusive with `--dataset`) |
| `--dataset FILE` | — | Load existing dataset JSON |
| `--epochs N` | prompted | Number of graph instances to generate |
| `--min-nodes N` | prompted | Min nodes per graph |
| `--max-nodes N` | prompted | Max nodes per graph |
| `--min-colors N` | prompted | Min colors (k) |
| `--max-colors N` | prompted | Max colors (k) |
| `--edge-prob F` | 0.4 | Edge generation probability |
| `--seed N` | None | Random seed for reproducibility |
| `--force-colorable` | off | All instances must be k-colorable |
| `--force-impossible` | off | All instances must NOT be k-colorable |
| `--save-dataset FILE` | None | Save generated dataset to file |
| `--model NAME` | `deepseek-r1:7b` | Ollama model for answering |
| `--base-url URL` | `http://10.0.2.2:11434` | Ollama endpoint |
| `--output FILE` | `results.json` | Results output path |
| `--delay F` | 0.0 | Seconds between LLM calls |
| `--log-dir DIR` | None | Write per-instance debug logs |
| `--verbose` | off | Print CoT to terminal for each instance |
| `--llm-cot-parser` | off | Enable LLM-based edge extraction from CoT |
| `--llm-cot-model NAME` | `deepseek-r1:1.5b` | Model for CoT parser |
| `--llm-cot-window N` | 1500 | CoT chunk size in characters |
| `--llm-cot-stride N` | 800 | Stride between chunks |

### `generate_dataset.py`

| Flag | Default | Description |
|---|---|---|
| `--epochs N` | 100 | Number of instances |
| `--min-nodes N` | 3 | Min nodes |
| `--max-nodes N` | 8 | Max nodes |
| `--min-colors N` | 2 | Min colors |
| `--max-colors N` | 4 | Max colors |
| `--edge-prob F` | 0.4 | Edge probability |
| `--seed N` | None | Random seed |
| `--force-colorable` | off | All instances colorable |
| `--force-impossible` | off | All instances impossible |
| `--output FILE` | `dataset.json` | Output path |
