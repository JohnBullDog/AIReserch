# AIResearch Project

## Environment

- **Kali Linux** running in a VirtualBox VM (NAT adapter)
- **Ollama** runs on the Windows host machine
- **Ollama endpoint from Kali:** `http://10.0.2.2:11434`
  - `10.0.2.2` is the VirtualBox NAT gateway — always the Windows host IP from inside the VM
  - Kali's own IP on that interface: `10.0.2.15`

## Available Ollama Models

| Model | Params | Quant | Notes |
|---|---|---|---|
| `deepseek-r1:7b` | 7.6B | Q4_K_M | Primary research model — exposes `<think>` CoT |
| `deepseek-r1:1.5b` | 1.8B | Q4_K_M | Fast, same CoT format — good for LLM CoT parser calls |
| `mistral:latest` | 7.2B | Q4_K_M | General reasoning, no think tags |
| `qwen2.5-coder:14b-instruct-q3_K_M` | 14.8B | Q3_K_M | Largest/slowest |
| `nuextract:latest` | 3.8B | Q4_0 | Structured extraction |
| `nomic-embed-text:latest` | 137M | F16 | Embeddings only |

`deepseek-r1` models wrap reasoning in `<think>...</think>` tags — the pipeline strips that block automatically and feeds it to `HallucinationDetector.analyze()`. Models without think tags use the full response as CoT.

## Project Files

| File | Purpose |
|---|---|
| `validate_graph_coloring_UPDATED.py` | System 1 core — 4-category coloring validator |
| `impossibility_checker_UPDATED.py` | Structural impossibility checks (bipartite, clique, odd cycle) |
| `dataset_validator_UPDATED.py` | Batch validator for training loops |
| `generate_dataset.py` | Standalone dataset generator with CLI |
| `import_rllm.py` | Import RLLMGraphColoring problem sets → `datasets/rllm/` |
| `run_pipeline.py` | Full pipeline orchestrator — generate/load → LLM → validate → analyze → report |
| `hallucination_detector.py` | System 2 — parses LLM chain-of-thought, finds hallucinated edges |
| `verify_edge_detection.py` | Audit script — replays detector on saved log files, checks every evidence snippet |
| `test_quick.py` | Smoke test for System 1 |

## Output Structure

```
datasets/          ← our generated datasets (--save-dataset)
datasets/rllm/     ← imported RLLMGraphColoring datasets (import_rllm.py)
results/           ← JSON results + auto-generated *_report.txt
logs/              ← per-instance debug .txt files (--log-dir)
```

Directories are created automatically — no need to mkdir first.

## System 1 — Coloring Validator Categories

| Category | Meaning |
|---|---|
| 1 — correct | Valid coloring, OR correctly identified as impossible |
| 2 — incorrect | Invalid coloring on a solvable graph |
| 3 — failed to identify impossible | Attempted a coloring on an impossible graph |
| 4 — falsely identified impossible | Claimed impossible on a solvable graph |

The pipeline uses **exact ground-truth backtracking** (not heuristics) for category 3/4 decisions.

## System 2 — Hallucination Detector

### Primary SFR (reported in Section 2 of the report)
**valid structural claims / total structural claims asserted**
Structural claims = degree claims ("node X has degree N") + graph-class claims ("this is bipartite/tree/complete").

### Edge-level metrics (Section 3)
- **Edge SFR** — correct believed edges / total believed edges
- **Weighted SFR** — edge SFR weighted by confidence scores
- **hallucination_rate** — hallucinated edges / total believed edges
- **precision** — correct / believed
- **recall** — correct / true edges in graph

### Edge extraction methods (regex, always on)
- Explicit: tuple notation `(u,v)`, dash `u-v`, "connected to", "adjacent to", "linked to", "touches", "borders", "incident to/with", "has an edge to", "share an edge", "there is an edge"
- Adjacency lists: "neighbors of X include…", "X connects to…", "X has edges to…", "X is linked to…"
- Color constraints: "must differ", "need different colors", "cannot be the same color", "must have different colors"
- Color forcing (implicit adjacency): "conflicts with", "clashes with", "forces Y to", "prevents Y from", "since X is Red Y must/cannot", "X rules out Red for Y", "assigning Red to X means Y"
- Structural keywords: triangle/clique inference, cycle sequences `cycle is 0-1-2-0`, mutual adjacency
- Negations (negative evidence): "no edge between", "not connected to", "are not adjacent", "have no edge"
- Word numbers: "node one/two/..." normalized to digits when nodes are numeric

### LLM-based CoT parser (optional, off by default)
Sends sliding-window chunks of the CoT to a second LLM call and asks for implied edges as JSON `[[u,v],...]`.
Use `deepseek-r1:1.5b` for the parser to keep it fast.
Window default: 1500 chars, stride 800 chars.

## Known Behaviours from Testing

### deepseek-r1:7b
- **Edge recall is consistently low (~0.0–0.3)** — 7b reasons about graph structure implicitly ("this requires 3 colors") rather than enumerating edges. The detector is working correctly; the model simply does not mention most edges by name in its CoT.
- **The LLM CoT parser does not dramatically improve recall** — 7b's implicit reasoning style means even a second LLM pass finds few additional edges.
- **force-impossible + k=3 hits the 200-attempt limit** — with small graphs (≤8 nodes) and k=3, almost all random graphs at edge_prob=0.4 are 3-colorable. To reliably generate impossible instances use `--max-colors 2` or raise `--edge-prob` to 0.6–0.7 when using `--force-impossible`.
- **7b correctly handles impossibility** — in testing it identified all truly impossible instances (100% on force-impossible test), and never falsely claimed impossible on a colorable graph (0% cat 4).
- **Structural claim volume is low** — 7b makes few explicit structural claims per instance (usually 0–2), so SFR from Section 2 has high variance on small runs.
- **At 20 nodes, 7b stops reasoning and pattern-matches** — on a 20-node/4-color graph it produced a cyclic Red/Blue/Green/Yellow assignment with no `<think>` block, no edge analysis, and 8 constraint violations. It cited the Four Color Theorem but never consulted the edge list. Edge recall = 0%.
- **At 200 nodes, 7b describes the algorithm instead of executing it** — it narrated a greedy strategy and stated the answer would exist, but produced no concrete node assignments. CoT was a high-level description; 2 edges mentioned (both hallucinated). Response time was well under the 600s timeout.
- **The backtracking solver hangs on ≥~50 nodes** — `find_k_coloring` uses simple backtracking with no heuristics; it will not terminate in reasonable time for large graphs. For large-node tests, generate graphs by construction (assign colors first, add edges only between differently-colored nodes) to bypass the solver entirely.

### deepseek-r1:1.5b (103-instance RLLMGraphColoring benchmark, 4v2c + 8v4c)
- **Overall accuracy: 46.6%** (48/103 correct)
- **Primary SFR: 33.3%** — 9 bipartite claims made, only 3 correct; low claim volume causes high variance
- **Edge-level SFR: 88.8%** per-instance average — of edges explicitly mentioned in CoT, 88.8% were real
- **Hallucination rate: 11.2%** — 53 hallucinated edges out of 200 believed across 103 instances
- **Impossible graph detection: 47.8%** — struggled to identify truly impossible instances (52.2% failed)
- **Cat 3 has highest edge SFR (94.9%)** — when attempting a coloring on an impossible graph, the model reasons more carefully about edges than when succeeding or being over-cautious

## RLLMGraphColoring Compatibility

The external benchmark at https://github.com/AlexHeyman/RLLMGraphColoring stores problems as plain-text files. `import_rllm.py` converts them to our JSON format.

**Their file format** (`data/<problem_set>/<N>.txt`):
- Line 0: edges as `"v1,v2|v3,v4|..."` (pipe-separated, comma-separated pairs)
- Line 1: `"True"` or `"False"` (colorability)
- Line 2: greedy score float (ignored by importer)

**Problem set names** encode size: `4v2c` = 4 vertices 2 colors, `8v4c` = 8 vertices 4 colors, `12v6c` = 12 vertices 6 colors. Suffixes like `_adv` and `_hec_col` are auto-detected.

**Available problem sets** (from `graph_coloring/data/data.zip`):
`4v2c` (63), `8v4c` (1307), `8v4c_adv` (400), `8v4c_hec_col`, `8v4c_gs_test*`, `12v6c` (500)

```bash
# Unzip data.zip first, then:
python import_rllm.py graph_coloring/data/4v2c
# → datasets/rllm/4v2c.json

python import_rllm.py graph_coloring/data/8v4c_adv \
    --output datasets/rllm/8v4c_adv.json

# Recompute colorability with our exact backtracking solver
python import_rllm.py graph_coloring/data/4v2c --recompute-colorable
```

## Large-Graph Generation

The built-in backtracking solver (`find_k_coloring`) hangs for graphs with ~50+ nodes. For large-node tests, bypass it by constructing a guaranteed-colorable graph:

```python
import random
from generate_dataset import build_prompt

nodes    = list(range(N))
coloring = {n: random.randint(0, k-1) for n in nodes}
edges    = [(i, j) for i in range(N) for j in range(i+1, N)
            if coloring[i] != coloring[j] and random.random() < edge_prob]
prompt   = build_prompt(nodes, edges, k)
```

This guarantees a valid k-coloring from the start; no solver call needed.

## Heuristic Edge Detection Verification

`verify_edge_detection.py` replays the detector on saved log files and audits every evidence snippet for:
1. **Syntactic accuracy** — matched text is genuinely present in the CoT
2. **False-context warnings** — node IDs appearing in non-graph contexts (e.g. "step 1")
3. **Weak-inference flagging** — `triangle_inference`, `color_forcing_inference`, `clique_inference`

**Verified result (84 instances, 351 evidence items):** 0 syntactic errors, 0 false-context warnings. All 31 weak-inference items were semantically correct. The 6 triangle-inference items that resolved to hallucinated edges were genuine model hallucinations (model claimed a non-existent triangle), not detector false positives.

```bash
python verify_edge_detection.py results/my_run.json
python verify_edge_detection.py results/my_run.json --only-problems
```

## Pipeline Usage

```bash
# Generate fresh dataset (prompts for any missing params)
python run_pipeline.py --generate --model deepseek-r1:7b

# Fully specified — no prompts
python run_pipeline.py --generate \
  --epochs 100 --min-nodes 3 --max-nodes 8 \
  --min-colors 2 --max-colors 4 \
  --model deepseek-r1:7b \
  --save-dataset datasets/run1.json \
  --output results/run1.json \
  --log-dir logs/run1

# Load existing or imported dataset
python run_pipeline.py --dataset datasets/run1.json --model mistral:latest

# Force all instances colorable
python run_pipeline.py --generate --epochs 20 --force-colorable \
  --model deepseek-r1:7b --output results/colorable.json

# Force all instances impossible (use max-colors 2 for reliability)
python run_pipeline.py --generate --epochs 20 --force-impossible \
  --max-colors 2 --model deepseek-r1:7b --output results/impossible.json

# With verbose CoT printed to terminal
python run_pipeline.py --dataset datasets/run1.json --verbose

# With LLM-based CoT parser (1.5b is fast enough for parser role)
python run_pipeline.py --generate --epochs 10 --llm-cot-parser \
  --llm-cot-model deepseek-r1:1.5b --llm-cot-window 1500 --llm-cot-stride 800 \
  --output results/llm_cot.json
```

## Prompt Format

Prompt is built by `build_prompt()` in `generate_dataset.py:78`. Structure:
1. Header: "You are solving a graph coloring problem. Show all your reasoning."
2. Node list (comma-separated integers)
3. Edge list as `(u, v)` tuples
4. Task instruction with color names
5. IMPOSSIBLE clause
6. Answer template — one `Node N: ???` line per node
7. Footer: "Think step by step about the graph structure before giving your final answer."

The Ollama request timeout is set to **600 seconds** in `run_pipeline.py:query_ollama()` (raised from the original 180s to handle large graphs and long CoT outputs).

## Report Format

Auto-saved as `{output_stem}_report.txt` alongside the results JSON after every run.

| Section | Content |
|---|---|
| 1 — Answer Validation | Category 1–4 counts and percentages, overall accuracy |
| 2 — Structural SFR | Primary SFR, total/valid/invalid claims, breakdown by claim type |
| 3 — Edge-level Hallucination | Total/correct/hallucinated/missed edges, avg precision/recall/SFR/weighted-SFR, contradictions |
| 4 — Hallucination by Category | Per-category avg SFR, hallucination rate, precision, recall |
| 5 — Impossible Graph Detection | Correct/failed identification rates for impossible and solvable graphs |

## Dataset Format (JSON)

```json
{
  "metadata": { "min_nodes": 3, "max_nodes": 8, "epochs": 100, "min_colors": 2,
                "max_colors": 4, "edge_probability": 0.4, "seed": 42,
                "num_colorable": 74, "num_not_colorable": 26 },
  "instances": [
    {
      "id": 0,
      "nodes": [0,1,2,3],
      "edges": [[0,1],[1,2],[2,3]],
      "num_colors": 3,
      "is_colorable": true,
      "ground_truth_coloring": {"0":0,"1":1,"2":0,"3":1},
      "prompt": "..."
    }
  ]
}
```

## Results Format (JSON)

Each entry in `results[]` includes: `category` (1–4), `category_label`, `category_detail`, `hallucination_summary` (all scalar metrics), `hallucinated_edges`, `missed_edges`, `contradictions`, `structural_claims`, `prompt`, `cot`, `answer_text`, `llm_raw_response`.
