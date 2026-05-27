#!/usr/bin/env python3
"""
Import an RLLMGraphColoring problem-set directory into our pipeline format.

Imported datasets are saved under datasets/rllm/ to keep them separate from
our own generated datasets (which live in datasets/).

Their data layout:
  data/<problem_set>/<N>.txt
    Line 0: edges as "v1,v2|v3,v4|..."  (pipe-separated, comma-separated pairs)
    Line 1: "True" or "False"

The problem-set directory name encodes graph size, e.g.:
  4v2c   → 4 vertices, 2 colors
  8v4c   → 8 vertices, 4 colors
  12v6c  → 12 vertices, 6 colors

Usage:
  # Auto-detect vertices/colors from directory name
  python import_rllm.py graph_coloring/data/4v2c

  # Override auto-detection
  python import_rllm.py graph_coloring/data/8v4c_adv \
      --num-vertices 8 --num-colors 4

  # Custom output path (must stay under datasets/rllm/ by convention)
  python import_rllm.py graph_coloring/data/4v2c \
      --output datasets/rllm/my_4v2c.json

The output JSON is directly loadable by run_pipeline.py:
  python run_pipeline.py --dataset datasets/rllm/4v2c.json --model deepseek-r1:7b

Directory layout:
  datasets/          ← our generated datasets
  datasets/rllm/     ← imported RLLMGraphColoring datasets
  results/           ← pipeline results (all runs)
  logs/              ← per-instance debug logs
"""

import argparse
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

from generate_dataset import build_adjacency, build_prompt, find_k_coloring


def _parse_set_name(name: str) -> Tuple[Optional[int], Optional[int]]:
    """'4v2c' -> (4, 2), '12v6c' -> (12, 6). Returns (None, None) on no match."""
    m = re.search(r'(\d+)v(\d+)c', name)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def _parse_data_file(path: Path) -> Tuple[List[Tuple[int, int]], bool]:
    """
    Parse one RLLMGraphColoring data file.
    Returns (edges, is_colorable).
    """
    # splitlines() without strip() so a blank line 0 (= no edges) is preserved.
    lines = path.read_text().splitlines()
    # Drop trailing blank lines only
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) < 2:
        raise ValueError(f"Expected 2 lines in {path}, got {len(lines)}")

    edge_str = lines[0].strip()
    if edge_str:
        edges = [
            tuple(int(v.strip()) for v in edge.split(','))
            for edge in edge_str.split('|')
            if edge.strip()
        ]
    else:
        edges = []

    is_colorable = lines[1].strip() == 'True'
    return edges, is_colorable


def import_problem_set(
    data_dir: Path,
    num_vertices: int,
    num_colors: int,
    recompute_colorable: bool = False,
) -> dict:
    """
    Convert a problem-set directory to our JSON format.

    recompute_colorable: if True, recompute is_colorable using our exact
    backtracking solver instead of trusting their stored value.
    """
    txt_files = sorted(
        data_dir.glob('*.txt'),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    if not txt_files:
        raise ValueError(f"No .txt files found in {data_dir}")

    instances = []
    for i, fpath in enumerate(txt_files):
        edges, is_colorable = _parse_data_file(fpath)
        nodes = list(range(num_vertices))

        if recompute_colorable:
            adj = build_adjacency(nodes, edges)
            coloring = find_k_coloring(adj, nodes, num_colors)
            is_colorable = coloring is not None
            gt_coloring = {str(k): v for k, v in coloring.items()} if coloring else None
        else:
            gt_coloring = None

        instances.append({
            "id": i,
            "nodes": nodes,
            "edges": [list(e) for e in edges],
            "num_colors": num_colors,
            "is_colorable": is_colorable,
            "ground_truth_coloring": gt_coloring,
            "prompt": build_prompt(nodes, edges, num_colors),
            "source_file": fpath.name,
        })

    num_colorable = sum(1 for inst in instances if inst["is_colorable"])
    return {
        "metadata": {
            "source": "RLLMGraphColoring",
            "problem_set": data_dir.name,
            "num_vertices": num_vertices,
            "num_colors": num_colors,
            "epochs": len(instances),
            "min_nodes": num_vertices,
            "max_nodes": num_vertices,
            "min_colors": num_colors,
            "max_colors": num_colors,
            "edge_probability": None,
            "seed": None,
            "num_colorable": num_colorable,
            "num_not_colorable": len(instances) - num_colorable,
        },
        "instances": instances,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import RLLMGraphColoring problem set into our pipeline format"
    )
    parser.add_argument(
        "data_dir",
        help="Path to a problem-set directory (e.g. graph_coloring/data/4v2c)",
    )
    parser.add_argument(
        "--num-vertices", type=int, default=None,
        help="Vertices per graph — auto-detected from dir name (e.g. '4v2c' → 4)",
    )
    parser.add_argument(
        "--num-colors", type=int, default=None,
        help="Colors per problem — auto-detected from dir name (e.g. '4v2c' → 2)",
    )
    parser.add_argument(
        "--output", default=None,
        help=(
            "Output JSON path. Defaults to datasets/rllm/<problem_set>.json "
            "to keep imported data separate from our generated datasets."
        ),
    )
    parser.add_argument(
        "--recompute-colorable", action="store_true",
        help=(
            "Recompute is_colorable using our exact backtracking solver "
            "instead of trusting the stored True/False. Also saves the "
            "ground-truth coloring when solvable."
        ),
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"Error: {data_dir} is not a directory")
        raise SystemExit(1)

    num_vertices = args.num_vertices
    num_colors = args.num_colors

    if num_vertices is None or num_colors is None:
        auto_v, auto_c = _parse_set_name(data_dir.name)
        if num_vertices is None:
            if auto_v is None:
                print(
                    f"Cannot auto-detect num-vertices from '{data_dir.name}'. "
                    "Use --num-vertices."
                )
                raise SystemExit(1)
            num_vertices = auto_v
        if num_colors is None:
            if auto_c is None:
                print(
                    f"Cannot auto-detect num-colors from '{data_dir.name}'. "
                    "Use --num-colors."
                )
                raise SystemExit(1)
            num_colors = auto_c

    out = Path(args.output) if args.output else Path("datasets/rllm") / f"{data_dir.name}.json"

    print(
        f"Importing '{data_dir.name}' "
        f"(vertices={num_vertices}, colors={num_colors}) ..."
    )
    if args.recompute_colorable:
        print("  (recomputing colorability with exact backtracking solver)")

    dataset = import_problem_set(
        data_dir, num_vertices, num_colors,
        recompute_colorable=args.recompute_colorable,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dataset, indent=2))

    m = dataset["metadata"]
    print(f"Saved {m['epochs']} instances → {out}")
    print(f"  Colorable:     {m['num_colorable']}")
    print(f"  Not colorable: {m['num_not_colorable']}")
    print()
    print("Run the pipeline with:")
    print(f"  python run_pipeline.py --dataset {out} --model deepseek-r1:7b")


if __name__ == "__main__":
    main()
