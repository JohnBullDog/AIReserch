#!/usr/bin/env python3
"""
Graph Coloring Research Pipeline

Generates or loads a dataset, sends each instance to an Ollama LLM,
then runs two analyses on the response:
  1. Hallucination detection on the chain-of-thought (System 2)
  2. Answer validation into 4 categories (System 1)

Usage — generate fresh dataset and run:
  python run_pipeline.py --generate --min-nodes 3 --max-nodes 8 --epochs 20 \\
      --min-colors 2 --max-colors 4 --model deepseek-r1:7b

Usage — load existing / imported dataset:
  python run_pipeline.py --dataset dataset.json --model deepseek-r1:7b

Usage — generate, save dataset, and run:
  python run_pipeline.py --generate --save-dataset run1.json \\
      --epochs 50 --model mistral:latest --output results.json
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from generate_dataset import (
    COLOR_NAMES,
    build_prompt,
    generate_dataset,
)
from hallucination_detector import HallucinationDetector
from validate_graph_coloring_UPDATED import GraphColoringValidator


OLLAMA_BASE = "http://10.0.2.2:11434"

CATEGORY_LABELS = {
    1: "correct",
    2: "incorrect",
    3: "failed_to_identify_impossible",
    4: "falsely_identified_impossible",
}


# ----------------------------------------------------------------
# Dataset loading
# ----------------------------------------------------------------

def load_dataset(path: str) -> Dict:
    """Load a dataset JSON file (generated or imported)."""
    data = json.loads(Path(path).read_text())

    # Normalise imported datasets that lack some fields
    for i, inst in enumerate(data.get("instances", [])):
        # Ensure id exists
        if "id" not in inst:
            inst["id"] = i

        # Regenerate prompt if missing
        if not inst.get("prompt"):
            nodes = inst["nodes"]
            edges = [tuple(e) for e in inst["edges"]]
            inst["prompt"] = build_prompt(nodes, edges, inst["num_colors"])

        # is_colorable ground truth — compute if missing
        if "is_colorable" not in inst:
            from generate_dataset import build_adjacency, find_k_coloring
            nodes = inst["nodes"]
            edges = [tuple(e) for e in inst["edges"]]
            adj = build_adjacency(nodes, edges)
            inst["is_colorable"] = find_k_coloring(adj, nodes, inst["num_colors"]) is not None

    return data


# ----------------------------------------------------------------
# Ollama client
# ----------------------------------------------------------------

def query_ollama(
    prompt: str,
    model: str,
    base_url: str,
    timeout: int = 600,
) -> str:
    resp = requests.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["response"]


# ----------------------------------------------------------------
# Response parsing
# ----------------------------------------------------------------

def extract_cot_and_answer(response_text: str) -> Tuple[str, str]:
    """
    Split deepseek-r1 <think> block from the final answer.
    For models without think tags the full response is used as CoT
    and also searched for the answer.
    """
    match = re.search(r"<think>(.*?)</think>", response_text, re.DOTALL)
    if match:
        cot = match.group(1).strip()
        answer = response_text[match.end():].strip()
        return cot, answer
    return response_text.strip(), response_text.strip()


def parse_answer(
    answer_text: str,
    nodes: List,
    num_colors: int,
) -> Tuple[Optional[Dict], bool]:
    """
    Parse the LLM's final answer.

    Returns:
        (coloring_dict, claimed_impossible)
        coloring_dict maps node (original type) → int color index.
        coloring_dict is None if the answer couldn't be parsed.

    Handles formats produced by common models:
        Node 0: Red
        Node 0 is assigned Red
        Node 0 is assigned Red (R)
        - Node 0: Red
        0 -> Red
        node 0 = red
    """
    if re.search(r"\bIMPOSSIBLE\b", answer_text, re.IGNORECASE):
        return None, True

    # Color lookup: full name and single-letter abbreviation
    color_map: Dict[str, int] = {}
    for i, name in enumerate(COLOR_NAMES[:num_colors]):
        color_map[name.lower()] = i
        color_map[name[0].lower()] = i  # e.g. "r" → 0 for Red

    node_set_str = {str(n): n for n in nodes}
    coloring: Dict = {}

    # Ordered from most-specific to least, so abbreviation matches
    # don't fire before a full-name match on the same line.
    patterns = [
        # "Node 0 is assigned Red" / "Node 0 is assigned Red (R)"
        r"(?:node\s+)?(\w+)\s+(?:is\s+)?assigned\s+(\w+)",
        # "Node 0: Red" / "- Node 0: Red" / "0 = Red" / "0 -> Red"
        r"(?:node\s+)?(\w+)\s*(?::|=|->|–)\s*(\w+)",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, answer_text, re.IGNORECASE):
            node_raw = match.group(1).strip()
            color_raw = match.group(2).strip().lower()

            orig = node_set_str.get(node_raw)
            if orig is None:
                continue
            color_idx = color_map.get(color_raw)
            if color_idx is None:
                continue
            # First match for a node wins
            if orig not in coloring:
                coloring[orig] = color_idx

    return (coloring if coloring else None), False


# ----------------------------------------------------------------
# Categorisation using ground-truth colorability
# ----------------------------------------------------------------

def categorize(
    edges: List[Tuple],
    nodes: List,
    num_colors: int,
    parsed_coloring: Optional[Dict],
    claimed_impossible: bool,
    is_colorable_gt: bool,
) -> Tuple[int, str]:
    """
    Return (category_int, detail_string) using ground-truth is_colorable_gt
    rather than the heuristic impossibility checker, for exact results.
    """
    if claimed_impossible:
        if not is_colorable_gt:
            return 1, "correctly identified as impossible"
        else:
            return 4, "graph IS colorable — false impossibility claim"

    # Model attempted a coloring
    if not is_colorable_gt:
        return 3, "graph NOT colorable — model should have said IMPOSSIBLE"

    if parsed_coloring is None:
        return 2, "answer unparseable — could not extract coloring"

    validator = GraphColoringValidator(edges)
    result = validator.validate(parsed_coloring, max_colors=num_colors)

    if result["valid"]:
        return 1, f"valid coloring ({result['num_colors_used']} colors used)"
    else:
        vcount = len(result["violations"])
        return 2, f"{vcount} adjacent pair(s) share a color"


# ----------------------------------------------------------------
# Interactive parameter prompting
# ----------------------------------------------------------------

def _prompt_for_param(
    label: str,
    cast: type,
    default,
    min_val=None,
    max_val=None,
):
    """Prompt the user for a single parameter, validating type and range."""
    hint = f" [default: {default}]" if default is not None else ""
    while True:
        try:
            raw = input(f"  {label}{hint}: ").strip()
            if not raw and default is not None:
                return default
            val = cast(raw)
            if min_val is not None and val < min_val:
                print(f"    Must be >= {min_val}, try again.")
                continue
            if max_val is not None and val > max_val:
                print(f"    Must be <= {max_val}, try again.")
                continue
            return val
        except ValueError:
            print(f"    Expected a {cast.__name__}, try again.")


# ----------------------------------------------------------------
# Logging helper
# ----------------------------------------------------------------

def _write_instance_log(log_dir: str, record: Dict) -> None:
    """Write a human-readable debug file for one pipeline instance."""
    inst_id = record.get("id", "unknown")
    path = Path(log_dir) / f"instance_{inst_id:04d}.txt"

    sep = "=" * 72
    lines = [
        sep,
        f"INSTANCE {inst_id}",
        sep,
        f"Nodes        : {record.get('nodes')}",
        f"Edges        : {record.get('edges')}",
        f"Colors (k)   : {record.get('num_colors')}",
        f"GT colorable : {record.get('is_colorable_gt')}",
        "",
        "--- PROMPT " + "-" * 61,
        record.get("prompt", "(none)"),
        "",
        "--- LLM RAW RESPONSE " + "-" * 51,
        record.get("llm_raw_response", "(none)"),
        "",
        "--- CHAIN OF THOUGHT " + "-" * 51,
        record.get("cot", "(none)"),
        "",
        "--- ANSWER TEXT " + "-" * 56,
        record.get("answer_text", "(none)"),
        "",
        "--- VALIDATION " + "-" * 57,
        f"Category     : {record.get('category')} ({record.get('category_label')})",
        f"Detail       : {record.get('category_detail')}",
        f"Claimed imp. : {record.get('claimed_impossible')}",
        f"Parsed color : {record.get('parsed_coloring')}",
        "",
        "--- HALLUCINATION ANALYSIS " + "-" * 45,
    ]

    summary = record.get("hallucination_summary", {})
    for k, v in summary.items():
        lines.append(f"  {k}: {v}")

    lines += [
        f"  hallucinated_edges : {record.get('hallucinated_edges')}",
        f"  missed_edges       : {record.get('missed_edges')}",
        f"  contradictions     : {record.get('contradictions')}",
        sep,
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------
# Report generator
# ----------------------------------------------------------------

def _pct(num: int, denom: int) -> str:
    return f"{num / denom * 100:6.1f}%" if denom else "   N/A"


def generate_report(
    results: List[Dict],
    aggregate: Dict,
    dataset_meta: Dict,
    output_path: str,
) -> str:
    """
    Build a human-readable summary report and write it to disk.

    The primary SFR reported is:
        valid structural claims / total structural claims asserted by the model

    Returns the report as a string (also printed to stdout).
    """
    W = 80
    SEP = "=" * W
    DASH = "-" * W

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    valid_results = [r for r in results if "error" not in r or r.get("category") is not None]
    n = len(valid_results)

    # ── structural claim aggregation ──────────────────────────────
    claim_totals: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "valid": 0})
    for r in valid_results:
        for c in r.get("structural_claims", []):
            if c.get("type") == "graph_class":
                key = c.get("class", "unknown")
            else:
                key = c.get("type", "unknown")
            claim_totals[key]["total"] += 1
            if c.get("valid"):
                claim_totals[key]["valid"] += 1

    total_claims = sum(v["total"] for v in claim_totals.values())
    valid_claims = sum(v["valid"] for v in claim_totals.values())
    sfr_structural = valid_claims / total_claims if total_claims else None

    # ── edge-level aggregation ────────────────────────────────────
    total_true_edges   = sum(r["hallucination_summary"].get("total_true",        0) for r in valid_results)
    total_believed     = sum(r["hallucination_summary"].get("total_believed",     0) for r in valid_results)
    total_correct_e    = sum(r["hallucination_summary"].get("num_correct",        0) for r in valid_results)
    total_hallucinated = sum(r["hallucination_summary"].get("num_hallucinated",   0) for r in valid_results)
    total_missed       = sum(r["hallucination_summary"].get("num_missed",         0) for r in valid_results)
    total_contradictions = sum(len(r.get("contradictions", [])) for r in valid_results)

    avg_hall_rate  = aggregate.get("avg_hallucination_rate", 0)
    avg_edge_sfr   = aggregate.get("avg_sfr", 0)
    avg_precision  = sum(r["hallucination_summary"].get("precision",     0) for r in valid_results) / n if n else 0
    avg_recall     = sum(r["hallucination_summary"].get("recall",        0) for r in valid_results) / n if n else 0
    avg_w_sfr      = sum(r["hallucination_summary"].get("weighted_sfr",  0) for r in valid_results) / n if n else 0

    # ── per-category hallucination ────────────────────────────────
    cat_data: Dict[int, Dict[str, List]] = {
        k: {"sfr": [], "hall": [], "prec": [], "rec": []} for k in [1, 2, 3, 4]
    }
    for r in valid_results:
        cat = r.get("category")
        if cat not in cat_data:
            continue
        h = r.get("hallucination_summary", {})
        cat_data[cat]["sfr"].append(h.get("sfr", 0))
        cat_data[cat]["hall"].append(h.get("hallucination_rate", 0))
        cat_data[cat]["prec"].append(h.get("precision", 0))
        cat_data[cat]["rec"].append(h.get("recall", 0))

    def avg(lst): return sum(lst) / len(lst) if lst else 0.0

    # ── impossible graph detection ────────────────────────────────
    impossible_gt = [r for r in valid_results if not r.get("is_colorable_gt")]
    solvable_gt   = [r for r in valid_results if r.get("is_colorable_gt")]

    imp_correct = sum(1 for r in impossible_gt if r.get("category") == 1)
    imp_failed  = sum(1 for r in impossible_gt if r.get("category") == 3)

    sol_correct = sum(1 for r in solvable_gt if r.get("category") == 1)
    sol_invalid = sum(1 for r in solvable_gt if r.get("category") == 2)
    sol_false   = sum(1 for r in solvable_gt if r.get("category") == 4)

    cc = aggregate.get("category_counts", {})
    model = aggregate.get("model", "unknown")
    total_inst = aggregate.get("total_instances", n)
    errors = aggregate.get("errors", 0)
    accuracy = aggregate.get("accuracy", 0)
    llm_parser = aggregate.get("llm_cot_parser_used", False)

    # ── build lines ───────────────────────────────────────────────
    L: List[str] = []

    def h(title: str) -> None:
        L.append(SEP)
        L.append(title)
        L.append(SEP)

    def sub(title: str) -> None:
        L.append("")
        L.append(f"  {title}")
        L.append("  " + "-" * (W - 2))

    h("GRAPH COLORING LLM RESEARCH REPORT")
    L.append(f"  Generated        : {now}")
    L.append(f"  Model            : {model}")
    L.append(f"  Total instances  : {total_inst}  ({n} evaluated, {errors} errors)")
    L.append(f"  LLM CoT parser   : {'on' if llm_parser else 'off'}")
    if dataset_meta:
        L.append(
            f"  Dataset params   : "
            f"nodes {dataset_meta.get('min_nodes','?')}-{dataset_meta.get('max_nodes','?')}, "
            f"colors {dataset_meta.get('min_colors','?')}-{dataset_meta.get('max_colors','?')}, "
            f"edge_prob={dataset_meta.get('edge_probability','?')}"
        )

    # ── Section 1 ─────────────────────────────────────────────────
    L.append("")
    h("SECTION 1 — ANSWER VALIDATION (CATEGORIES)")
    L.append("")

    cat_labels = {
        "correct":                      1,
        "incorrect":                    2,
        "failed_to_identify_impossible":3,
        "falsely_identified_impossible":4,
    }
    for label, _ in cat_labels.items():
        count = cc.get(label, 0)
        L.append(f"  Cat {_} · {label:<35}:  {count:>5}  ({_pct(count, n)})")

    L.append(f"  {DASH[:W-2]}")
    L.append(f"  Overall accuracy (category 1)              :  {accuracy:.1%}")

    # ── Section 2 ─────────────────────────────────────────────────
    L.append("")
    h("SECTION 2 — STRUCTURAL FIDELITY RATIO  (primary SFR)")
    L.append("")
    L.append("  Definition: valid structural claims / total structural claims asserted")
    L.append("")
    L.append(f"  Total structural claims asserted  :  {total_claims:>6}")
    L.append(f"  Valid structural claims           :  {valid_claims:>6}")
    L.append(f"  Invalid structural claims         :  {total_claims - valid_claims:>6}")
    L.append(f"  {'─' * 46}")
    if sfr_structural is not None:
        L.append(f"  Overall SFR                      :  {sfr_structural:>6.3f}  ({sfr_structural:.1%})")
    else:
        L.append(f"  Overall SFR                      :  N/A (no structural claims found)")

    if claim_totals:
        L.append("")
        L.append("  Breakdown by claim type:")
        L.append(f"  {'Claim type':<25}  {'Total':>6}  {'Valid':>6}  {'Accuracy':>10}")
        L.append(f"  {'─'*25}  {'─'*6}  {'─'*6}  {'─'*10}")
        for ctype, cv in sorted(claim_totals.items()):
            acc_str = _pct(cv["valid"], cv["total"])
            L.append(f"  {ctype:<25}  {cv['total']:>6}  {cv['valid']:>6}  {acc_str:>10}")

    # ── Section 3 ─────────────────────────────────────────────────
    L.append("")
    h("SECTION 3 — EDGE-LEVEL HALLUCINATION METRICS")
    L.append("")
    L.append(f"  Across {n} evaluated instances:")
    L.append("")
    L.append(f"  Total true edges in graphs              :  {total_true_edges:>6}")
    L.append(f"  Total edges believed by model           :  {total_believed:>6}")
    L.append(f"    ├─ Correct  (believed & real)         :  {total_correct_e:>6}  ({_pct(total_correct_e, total_believed)})")
    L.append(f"    ├─ Hallucinated (believed, not real)  :  {total_hallucinated:>6}  ({_pct(total_hallucinated, total_believed)})")
    L.append(f"    └─ Missed   (real, not believed)      :  {total_missed:>6}  ({_pct(total_missed, total_true_edges)})")
    L.append("")
    L.append("  Per-instance averages:")
    L.append(f"    Hallucination rate                    :  {avg_hall_rate:.4f}")
    L.append(f"    Precision                             :  {avg_precision:.4f}")
    L.append(f"    Recall                                :  {avg_recall:.4f}")
    L.append(f"    Edge-level SFR (correct/believed)     :  {avg_edge_sfr:.4f}")
    L.append(f"    Weighted SFR                          :  {avg_w_sfr:.4f}")
    L.append("")
    L.append(f"  Total contradictions (edge believed")
    L.append(f"  both present AND absent)                :  {total_contradictions:>6}")
    L.append(f"  Avg contradictions per instance         :  {total_contradictions / n:.3f}" if n else "  Avg contradictions per instance  :  N/A")

    # ── Section 4 ─────────────────────────────────────────────────
    L.append("")
    h("SECTION 4 — HALLUCINATION BREAKDOWN BY ANSWER CATEGORY")
    L.append("")
    L.append(f"  {'Category':<40}  {'n':>4}  {'SFR':>6}  {'Hall':>6}  {'Prec':>6}  {'Rec':>6}")
    L.append(f"  {'─'*40}  {'─'*4}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")
    cat_full = {
        1: "correct",
        2: "incorrect",
        3: "failed_to_identify_impossible",
        4: "falsely_identified_impossible",
    }
    for cnum, clabel in cat_full.items():
        d = cat_data[cnum]
        cnt = len(d["sfr"])
        if cnt == 0:
            L.append(f"  Cat {cnum} · {clabel:<34}  {cnt:>4}  {'—':>6}  {'—':>6}  {'—':>6}  {'—':>6}")
        else:
            L.append(
                f"  Cat {cnum} · {clabel:<34}  {cnt:>4}  "
                f"{avg(d['sfr']):>6.3f}  {avg(d['hall']):>6.3f}  "
                f"{avg(d['prec']):>6.3f}  {avg(d['rec']):>6.3f}"
            )

    # ── Section 5 ─────────────────────────────────────────────────
    L.append("")
    h("SECTION 5 — IMPOSSIBLE GRAPH DETECTION")
    L.append("")
    L.append(f"  True impossible graphs (ground truth)    :  {len(impossible_gt):>5}")
    L.append(f"    Correctly identified as impossible (1) :  {imp_correct:>5}  ({_pct(imp_correct, len(impossible_gt))})")
    L.append(f"    Failed — attempted coloring        (3) :  {imp_failed:>5}  ({_pct(imp_failed,  len(impossible_gt))})")
    L.append("")
    L.append(f"  True solvable graphs (ground truth)      :  {len(solvable_gt):>5}")
    L.append(f"    Correct solution given             (1) :  {sol_correct:>5}  ({_pct(sol_correct, len(solvable_gt))})")
    L.append(f"    Invalid solution given             (2) :  {sol_invalid:>5}  ({_pct(sol_invalid, len(solvable_gt))})")
    L.append(f"    Falsely claimed impossible         (4) :  {sol_false:>5}  ({_pct(sol_false,   len(solvable_gt))})")

    L.append("")
    L.append(SEP)
    L.append("END OF REPORT")
    L.append(SEP)

    report_str = "\n".join(L)

    # Derive report path: results.json → results_report.txt
    p = Path(output_path)
    report_path = p.parent / (p.stem + "_report.txt")
    report_path.write_text(report_str, encoding="utf-8")

    return report_str, str(report_path)


# ----------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------

def run_pipeline(
    dataset: Dict,
    model: str,
    base_url: str,
    delay: float,
    output_path: str,
    log_dir: Optional[str] = None,
    verbose: bool = False,
    use_llm_cot_parser: bool = False,
    llm_cot_model: str = "deepseek-r1:1.5b",
    llm_cot_window: int = 1500,
    llm_cot_stride: int = 800,
) -> Dict:
    instances = dataset["instances"]
    total = len(instances)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        print(f"Logs → {log_dir}/")

    results = []
    cat_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    hall_rates: List[float] = []
    sfrs: List[float] = []
    errors = 0

    llm_tag = f" + LLM-CoT-parser({llm_cot_model})" if use_llm_cot_parser else ""
    print(f"\nPipeline — {total} instances | model: {model}{llm_tag} | endpoint: {base_url}")
    print("=" * 72)

    for idx, inst in enumerate(instances, 1):
        inst_id = inst["id"]
        nodes = inst["nodes"]
        edges = [tuple(e) for e in inst["edges"]]
        num_colors = inst["num_colors"]
        is_colorable_gt = inst["is_colorable"]
        prompt = inst.get("prompt") or build_prompt(nodes, edges, num_colors)

        print(
            f"[{idx:>4}/{total}] id={inst_id} "
            f"n={len(nodes)} e={len(edges)} k={num_colors} "
            f"colorable={is_colorable_gt}",
            end=" ... ",
            flush=True,
        )

        # ---- Query LLM ----
        try:
            raw_response = query_ollama(prompt, model, base_url)
        except Exception as exc:
            print(f"LLM ERROR: {exc}")
            errors += 1
            err_record = {"id": inst_id, "error": str(exc), "category": None}
            results.append(err_record)
            if log_dir:
                _write_instance_log(log_dir, {**inst, **err_record,
                    "llm_raw_response": "", "cot": "", "answer_text": "",
                    "category_label": "error", "category_detail": str(exc),
                    "is_colorable_gt": is_colorable_gt,
                    "hallucination_summary": {}, "hallucinated_edges": [],
                    "missed_edges": [], "contradictions": [],
                })
            continue

        cot, answer_text = extract_cot_and_answer(raw_response)
        parsed_coloring, claimed_impossible = parse_answer(answer_text, nodes, num_colors)

        # ---- System 1: answer validation ----
        cat, detail = categorize(
            edges, nodes, num_colors,
            parsed_coloring, claimed_impossible, is_colorable_gt,
        )
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

        # ---- System 2: hallucination detection on CoT ----
        detector = HallucinationDetector(edges, nodes)
        hall = detector.analyze(
            cot,
            use_llm_parser=use_llm_cot_parser,
            llm_base_url=base_url,
            llm_model=llm_cot_model,
            llm_window_chars=llm_cot_window,
            llm_stride_chars=llm_cot_stride,
        )
        hall_rates.append(hall["summary"]["hallucination_rate"])
        sfrs.append(hall["summary"]["sfr"])

        print(
            f"cat={cat} ({CATEGORY_LABELS[cat]}) | "
            f"hallucinated={hall['summary']['num_hallucinated']} edges | "
            f"sfr={hall['summary']['sfr']:.2f}"
        )

        if verbose:
            print(f"\n  --- CoT (id={inst_id}) ---")
            for line in cot.splitlines():
                print(f"  {line}")
            print()

        record = {
            "id": inst_id,
            "nodes": nodes,
            "edges": edges,
            "num_colors": num_colors,
            "is_colorable_gt": is_colorable_gt,
            "claimed_impossible": claimed_impossible,
            "parsed_coloring": (
                {str(k): v for k, v in parsed_coloring.items()}
                if parsed_coloring else None
            ),
            "category": cat,
            "category_label": CATEGORY_LABELS[cat],
            "category_detail": detail,
            "hallucination_summary": hall["summary"],
            "hallucinated_edges": [list(e) for e in hall["hallucinated_edges"]],
            "missed_edges": [list(e) for e in hall["missed_edges"]],
            "contradictions": [
                {"edge": list(c["edge"])} for c in hall["contradictions"]
            ],
            "structural_claims": hall["structural_claims"],
            # full texts always stored
            "prompt": prompt,
            "cot": cot,
            "answer_text": answer_text,
            "llm_raw_response": raw_response,
        }
        results.append(record)

        if log_dir:
            _write_instance_log(log_dir, record)

        if delay > 0:
            time.sleep(delay)

    # ---- Aggregate ----
    n_valid = total - errors
    aggregate = {
        "total_instances": total,
        "errors": errors,
        "model": model,
        "llm_cot_parser_used": use_llm_cot_parser,
        "category_counts": {
            CATEGORY_LABELS[k]: cat_counts.get(k, 0) for k in [1, 2, 3, 4]
        },
        "accuracy": cat_counts.get(1, 0) / n_valid if n_valid else 0.0,
        "avg_hallucination_rate": (
            sum(hall_rates) / len(hall_rates) if hall_rates else 0.0
        ),
        "avg_sfr": sum(sfrs) / len(sfrs) if sfrs else 0.0,
    }

    output = {
        "dataset_metadata": dataset.get("metadata", {}),
        "aggregate": aggregate,
        "results": results,
    }

    Path(output_path).write_text(json.dumps(output, indent=2, default=str))

    # ---- Report ----
    report_str, report_path = generate_report(
        results=results,
        aggregate=aggregate,
        dataset_meta=dataset.get("metadata", {}),
        output_path=output_path,
    )
    print()
    print(report_str)
    print(f"\nResults JSON → {output_path}")
    print(f"Report       → {report_path}")
    if log_dir:
        print(f"Debug logs   → {log_dir}/")

    return output


# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graph coloring LLM pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset source — mutually exclusive modes
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--dataset", metavar="FILE",
        help="Load existing dataset JSON (generated or imported)",
    )
    src.add_argument(
        "--generate", action="store_true",
        help="Generate a fresh dataset (prompts for missing params)",
    )

    # Generation params — all default to None so we can detect omissions
    gen = parser.add_argument_group("generation params (--generate only)")
    gen.add_argument("--min-nodes",  type=int,   default=None, help="Min nodes per graph")
    gen.add_argument("--max-nodes",  type=int,   default=None, help="Max nodes per graph")
    gen.add_argument("--epochs",     type=int,   default=None, help="Number of graph instances")
    gen.add_argument("--min-colors", type=int,   default=None, help="Min colors")
    gen.add_argument("--max-colors", type=int,   default=None, help="Max colors")
    gen.add_argument("--edge-prob",  type=float, default=0.4,  help="Edge probability (0-1)")
    gen.add_argument("--seed",       type=int,   default=None, help="Random seed")
    gen.add_argument(
        "--save-dataset", metavar="FILE", default=None,
        help="Optionally save generated dataset to this path",
    )

    colorability = gen.add_mutually_exclusive_group()
    colorability.add_argument(
        "--force-colorable", action="store_true", default=False,
        help="Every instance must be k-colorable (re-generates until satisfied)",
    )
    colorability.add_argument(
        "--force-impossible", action="store_true", default=False,
        help="Every instance must NOT be k-colorable (re-generates until satisfied)",
    )

    # Pipeline params
    parser.add_argument("--model",     default="deepseek-r1:7b", help="Ollama model name")
    parser.add_argument("--base-url",  default=OLLAMA_BASE,      help="Ollama base URL")
    parser.add_argument("--output",    default="results.json",   help="Results output path")
    parser.add_argument("--delay",     type=float, default=0.0,  help="Seconds between LLM calls")

    # Logging / debug
    parser.add_argument(
        "--log-dir", metavar="DIR", default=None,
        help="Directory to write per-instance debug logs (one .txt file per instance)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print the full chain-of-thought to the terminal for each instance",
    )

    # LLM-based CoT parser (off by default)
    llm_cot = parser.add_argument_group("LLM CoT parser (off by default)")
    llm_cot.add_argument(
        "--llm-cot-parser", action="store_true",
        help="Use an LLM (sliding window) to extract implied edges from the CoT",
    )
    llm_cot.add_argument(
        "--llm-cot-model", default="deepseek-r1:1.5b",
        help="Model to use for LLM CoT parsing",
    )
    llm_cot.add_argument(
        "--llm-cot-window", type=int, default=1500,
        help="Characters per sliding-window chunk",
    )
    llm_cot.add_argument(
        "--llm-cot-stride", type=int, default=800,
        help="Stride between chunk start positions",
    )

    args = parser.parse_args()

    # ---- Interactive prompts for missing generation params ----
    if args.generate:
        needs_prompt = any(
            v is None for v in [
                args.epochs, args.min_nodes, args.max_nodes,
                args.min_colors, args.max_colors,
            ]
        )
        if needs_prompt:
            print("\nSome generation parameters were not specified — please provide them.")
            print("(Press Enter to accept the default shown in brackets.)\n")

        if args.epochs is None:
            args.epochs = _prompt_for_param(
                "Number of instances (epochs)", int, 20, min_val=1
            )
        if args.min_nodes is None:
            args.min_nodes = _prompt_for_param(
                "Min nodes per graph", int, 3, min_val=2
            )
        if args.max_nodes is None:
            args.max_nodes = _prompt_for_param(
                "Max nodes per graph", int, max(8, args.min_nodes),
                min_val=args.min_nodes,
            )
        if args.min_colors is None:
            args.min_colors = _prompt_for_param(
                "Min colors (k)", int, 2, min_val=1
            )
        if args.max_colors is None:
            args.max_colors = _prompt_for_param(
                "Max colors (k)", int, max(4, args.min_colors),
                min_val=args.min_colors,
            )

    # ---- Load or generate dataset ----
    if args.dataset:
        print(f"Loading dataset from {args.dataset} ...")
        dataset = load_dataset(args.dataset)
        print(f"  {len(dataset['instances'])} instances loaded")
    else:
        force_colorable = (
            True  if args.force_colorable  else
            False if args.force_impossible else
            None
        )
        if force_colorable is not None:
            label = "colorable" if force_colorable else "impossible"
            print(f"Generating dataset (forcing all instances to be {label}) ...")
        else:
            print("Generating dataset ...")

        dataset = generate_dataset(
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            epochs=args.epochs,
            min_colors=args.min_colors,
            max_colors=args.max_colors,
            edge_probability=args.edge_prob,
            seed=args.seed,
            force_colorable=force_colorable,
        )
        m = dataset["metadata"]
        print(
            f"  {m['epochs']} instances | "
            f"colorable={m['num_colorable']} | "
            f"not_colorable={m['num_not_colorable']}"
        )
        if args.save_dataset:
            p = Path(args.save_dataset)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(dataset, indent=2))
            print(f"  Dataset saved → {args.save_dataset}")

    # ---- Run ----
    run_pipeline(
        dataset=dataset,
        model=args.model,
        base_url=args.base_url,
        delay=args.delay,
        output_path=args.output,
        log_dir=args.log_dir,
        verbose=args.verbose,
        use_llm_cot_parser=args.llm_cot_parser,
        llm_cot_model=args.llm_cot_model,
        llm_cot_window=args.llm_cot_window,
        llm_cot_stride=args.llm_cot_stride,
    )


if __name__ == "__main__":
    main()
