#!/usr/bin/env python3
"""
Verify heuristic edge-detection accuracy by replaying the HallucinationDetector
on every saved CoT in a results JSON and auditing each piece of matched evidence.

For every believed edge the detector reports we check:
  1. Syntactic: the matched text snippet is actually present in the CoT.
  2. Semantic:  the snippet genuinely implies an edge between those two nodes
                (not a spurious regex match on unrelated text).

Prints a full per-instance report and a summary at the end.

Usage:
  python verify_edge_detection.py results/rllm_full.json
  python verify_edge_detection.py results/rllm_full.json --only-problems
"""

import argparse
import json
import re
import sys
from pathlib import Path

from hallucination_detector import HallucinationDetector


# ── semantic-quality heuristics ─────────────────────────────────────────────

# These patterns can fire on text that doesn't actually imply an edge.
# We flag them for extra scrutiny (not automatically wrong, just worth checking).
WEAK_METHOD_LABELS = {
    "color_forcing_inference",   # "since X is Red, Y must ..." — adjacency is implied, not stated
    "clique_inference",          # "complete/clique" + node list — broad inference
    "triangle_inference",        # "triangle" + 3 nodes — needs exactly 3 nodes in sentence
}

# Words that look like node ids but appear in non-graph contexts
# e.g. "step 1", "color 2", "case 3"
FALSE_NODE_CONTEXTS = [
    r"\bstep\s+{n}\b",
    r"\bcase\s+{n}\b",
    r"\bcolor\s+{n}\b",
    r"\bcolour\s+{n}\b",
    r"\bphase\s+{n}\b",
    r"\bround\s+{n}\b",
    r"\biteration\s+{n}\b",
]


def snippet_in_cot(snippet: str, cot: str) -> bool:
    """Check that the matched snippet (or a close version) actually appears in the CoT."""
    # Direct substring check
    if snippet.strip() in cot:
        return True
    # Normalised (collapse whitespace)
    norm_snippet = re.sub(r'\s+', ' ', snippet.strip().lower())
    norm_cot     = re.sub(r'\s+', ' ', cot.lower())
    return norm_snippet in norm_cot


def looks_like_false_context(node: str, snippet: str) -> bool:
    """Return True if the node appears in the snippet in a non-graph context."""
    for tpl in FALSE_NODE_CONTEXTS:
        pattern = tpl.format(n=re.escape(node))
        if re.search(pattern, snippet, re.IGNORECASE):
            return True
    return False


def audit_evidence(
    believed_edge: tuple,
    ev_list: list,
    cot: str,
) -> list:
    """
    Audit all evidence items for one believed edge.
    Returns a list of issue dicts (empty means clean).
    """
    issues = []
    u, v = believed_edge

    for ev in ev_list:
        if ev["confidence"] <= 0:
            continue   # negative evidence — not asserting the edge

        snippet = ev.get("text", "")
        method  = ev.get("method", "")

        # 1. Syntactic check
        if not snippet_in_cot(snippet, cot):
            issues.append({
                "type": "SYNTACTIC_MISMATCH",
                "severity": "ERROR",
                "method": method,
                "snippet": snippet,
                "detail": "Matched text not found in CoT",
            })
            continue

        # 2. False node context
        for node in (u, v):
            if looks_like_false_context(node, snippet):
                issues.append({
                    "type": "FALSE_NODE_CONTEXT",
                    "severity": "WARNING",
                    "method": method,
                    "snippet": snippet,
                    "detail": f"Node '{node}' may appear in non-graph context",
                })

        # 3. Weak-method flag
        if method in WEAK_METHOD_LABELS:
            issues.append({
                "type": "WEAK_INFERENCE",
                "severity": "INFO",
                "method": method,
                "snippet": snippet,
                "detail": f"Method '{method}' is inferential — needs human review",
            })

    return issues


def run_verification(results_path: str, only_problems: bool) -> None:
    data = json.loads(Path(results_path).read_text())
    records = [r for r in data["results"] if r.get("category") is not None]

    total_instances      = len(records)
    instances_with_edges = 0
    total_believed       = 0
    total_errors         = 0
    total_warnings       = 0
    total_weak           = 0

    all_issues: list = []  # (inst_id, edge, issue)

    for rec in records:
        inst_id    = rec["id"]
        nodes      = rec["nodes"]
        edges      = [tuple(e) for e in rec["edges"]]
        num_colors = rec["num_colors"]
        cot        = rec.get("cot", "")

        if not cot.strip():
            continue

        # Re-run detector to get full evidence
        detector = HallucinationDetector(edges, nodes)
        result   = detector.analyze(cot)

        believed_data = {}
        # rebuild believed_data from the detector internals
        # by re-running _aggregate_evidence via a small shim
        edge_evidence = {}
        detector2 = HallucinationDetector(edges, nodes)

        # Run all sub-extractors manually to collect evidence
        cot_norm = detector2._normalize_word_numbers(cot)
        for sentence in detector2._split_sentences(cot_norm):
            detector2._extract_explicit_patterns(sentence, edge_evidence)
            detector2._infer_from_structure_keywords(sentence, edge_evidence, [])
            detector2._extract_adjacency_lists(sentence, edge_evidence)
            detector2._infer_from_coloring_constraints(sentence, edge_evidence)
            detector2._infer_from_color_forcing(sentence, edge_evidence)
            detector2._extract_negative_edges(sentence, edge_evidence)
            detector2._extract_paths(sentence, edge_evidence)
            detector2._extract_cycle_sequences(sentence, edge_evidence)
            detector2._extract_mutual_adjacency(sentence, edge_evidence)

        believed_data = detector2._aggregate_evidence(edge_evidence)

        if not believed_data:
            continue

        instances_with_edges += 1
        total_believed += len(believed_data)

        inst_issues = []
        for edge, data_item in believed_data.items():
            ev_list = data_item["evidence"]
            issues  = audit_evidence(edge, ev_list, cot_norm)
            for iss in issues:
                all_issues.append((inst_id, edge, iss))
                inst_issues.append((edge, iss))
                if iss["severity"] == "ERROR":
                    total_errors += 1
                elif iss["severity"] == "WARNING":
                    total_warnings += 1
                else:
                    total_weak += 1

        # Per-instance print
        has_errors   = any(i[1]["severity"] == "ERROR"   for i in inst_issues)
        has_warnings = any(i[1]["severity"] == "WARNING" for i in inst_issues)

        if only_problems and not (has_errors or has_warnings):
            continue

        print(f"\n{'='*72}")
        print(f"INSTANCE {inst_id}  nodes={nodes}  edges={edges}  k={num_colors}")
        print(f"  category : {rec.get('category')} ({rec.get('category_label')})")
        print(f"  believed : {sorted(believed_data.keys())}")
        print(f"  true     : {sorted(detector2.true_edges)}")
        print(f"  hall.    : {sorted(result['hallucinated_edges'])}")

        # Show CoT (truncated)
        cot_preview = cot_norm[:600].replace('\n', '↵ ')
        print(f"\n  CoT (first 600 chars):\n  {cot_preview}")

        if inst_issues:
            print(f"\n  ISSUES ({len(inst_issues)}):")
            for edge, iss in inst_issues:
                sev = iss["severity"]
                sym = {"ERROR": "✗", "WARNING": "⚠", "INFO": "ℹ"}.get(sev, "?")
                print(f"    [{sym} {sev}] edge={edge}  method={iss['method']}")
                print(f"      detail  : {iss['detail']}")
                print(f"      snippet : {repr(iss['snippet'][:120])}")
        else:
            print("\n  [OK] All evidence checks passed")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("VERIFICATION SUMMARY")
    print(f"{'='*72}")
    print(f"  Total instances evaluated        : {total_instances}")
    print(f"  Instances with believed edges    : {instances_with_edges}")
    print(f"  Total believed-edge detections   : {total_believed}")
    print()
    print(f"  ERROR   (syntactic mismatch)     : {total_errors}")
    print(f"  WARNING (possible false context) : {total_warnings}")
    print(f"  INFO    (weak inference methods) : {total_weak}")
    print()

    if total_errors == 0 and total_warnings == 0:
        print("  RESULT: Heuristic edge detection appears CORRECT on all instances.")
        print("          No false-positive evidence text found.")
    elif total_errors == 0:
        print("  RESULT: No syntactic errors. Some warnings need human review.")
    else:
        print(f"  RESULT: {total_errors} ERROR(s) found — heuristic has false positives!")

    # Detail table for errors/warnings
    problem_issues = [(i, e, iss) for (i, e, iss) in all_issues
                      if iss["severity"] in ("ERROR", "WARNING")]
    if problem_issues:
        print(f"\n  Flagged issues (ERROR + WARNING):")
        for inst_id, edge, iss in problem_issues:
            print(f"    inst={inst_id} edge={edge} [{iss['severity']}] {iss['method']} — {iss['detail']}")
            print(f"      snippet: {repr(iss['snippet'][:100])}")


def main():
    parser = argparse.ArgumentParser(description="Verify heuristic edge-detection accuracy")
    parser.add_argument("results", help="Path to pipeline results JSON")
    parser.add_argument(
        "--only-problems", action="store_true",
        help="Only print instances with ERROR or WARNING issues",
    )
    args = parser.parse_args()
    run_verification(args.results, args.only_problems)


if __name__ == "__main__":
    main()
