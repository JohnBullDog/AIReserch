#!/usr/bin/env python3
"""
Graph Coloring Dataset Generator

Usage:
  python generate_dataset.py --min-nodes 3 --max-nodes 8 --epochs 100 \
      --min-colors 2 --max-colors 4 --output dataset.json
"""

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


COLOR_NAMES = ["Red", "Blue", "Green", "Yellow", "Purple", "Orange", "Cyan", "Magenta"]


# ----------------------------------------------------------------
# Graph generation
# ----------------------------------------------------------------

def generate_random_graph(
    num_nodes: int,
    edge_probability: float,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    nodes = list(range(num_nodes))
    edges = [
        (i, j)
        for i in range(num_nodes)
        for j in range(i + 1, num_nodes)
        if random.random() < edge_probability
    ]
    return nodes, edges


def build_adjacency(nodes: List[int], edges: List[Tuple[int, int]]) -> Dict[int, Set[int]]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for n in nodes:
        _ = adj[n]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    return adj


def find_k_coloring(
    adj: Dict[int, Set[int]],
    nodes: List[int],
    k: int,
) -> Optional[Dict[int, int]]:
    """Backtracking exact k-colorability check. Returns coloring or None."""
    coloring: Dict[int, int] = {}

    def backtrack(idx: int) -> bool:
        if idx == len(nodes):
            return True
        node = nodes[idx]
        used = {coloring[nb] for nb in adj[node] if nb in coloring}
        for color in range(k):
            if color not in used:
                coloring[node] = color
                if backtrack(idx + 1):
                    return True
                del coloring[node]
        return False

    return dict(coloring) if backtrack(0) else None


# ----------------------------------------------------------------
# Prompt builder
# ----------------------------------------------------------------

def build_prompt(
    nodes: List,
    edges: List[Tuple],
    num_colors: int,
) -> str:
    node_str = ", ".join(str(n) for n in nodes)
    edge_str = (
        ", ".join(f"({u}, {v})" for u, v in edges)
        if edges else "none"
    )
    colors = COLOR_NAMES[:num_colors]
    color_str = ", ".join(colors)
    lines = [f"Node {n}: ???" for n in nodes]
    example_format = "\n".join(lines)

    return (
        "You are solving a graph coloring problem. Show all your reasoning.\n\n"
        f"Graph:\n"
        f"  Nodes : {node_str}\n"
        f"  Edges : {edge_str}\n\n"
        f"Task: Assign one of {num_colors} color(s) ({color_str}) to every node "
        "so that no two adjacent nodes share the same color.\n\n"
        f"If it is IMPOSSIBLE to color this graph with {num_colors} color(s), "
        "write exactly on its own line:\n"
        "  IMPOSSIBLE\n\n"
        "Otherwise provide every node's assignment in this exact format "
        "(one line per node, no extra text after the list):\n"
        f"{example_format}\n\n"
        "Think step by step about the graph structure before giving your final answer."
    )


# ----------------------------------------------------------------
# Dataset generation
# ----------------------------------------------------------------

def generate_dataset(
    min_nodes: int,
    max_nodes: int,
    epochs: int,
    min_colors: int,
    max_colors: int,
    edge_probability: float = 0.4,
    seed: Optional[int] = None,
    force_colorable: Optional[bool] = None,
    max_attempts: int = 200,
) -> Dict:
    """
    Args:
        force_colorable: None = no constraint (mixed).
                         True  = every instance must be k-colorable.
                         False = every instance must NOT be k-colorable.
        max_attempts:    Max re-tries per instance when force_colorable is set.
    """
    if seed is not None:
        random.seed(seed)

    instances = []

    for i in range(epochs):
        num_nodes = random.randint(min_nodes, max_nodes)
        num_colors = random.randint(min_colors, max_colors)

        # Keep regenerating until the colorability constraint is satisfied
        for attempt in range(max_attempts):
            nodes, edges = generate_random_graph(num_nodes, edge_probability)
            adj = build_adjacency(nodes, edges)
            coloring = find_k_coloring(adj, nodes, num_colors)
            is_colorable = coloring is not None

            if force_colorable is None:
                break                        # no constraint — accept immediately
            if force_colorable and is_colorable:
                break                        # wanted colorable, got colorable
            if not force_colorable and not is_colorable:
                break                        # wanted impossible, got impossible
        else:
            # Constraint could not be satisfied — accept last attempt and warn
            print(
                f"  [warn] instance {i}: could not satisfy colorability constraint "
                f"after {max_attempts} attempts; using last graph as-is."
            )

        instances.append({
            "id": i,
            "nodes": nodes,
            "edges": edges,
            "num_colors": num_colors,
            "is_colorable": is_colorable,
            # string keys for JSON compatibility
            "ground_truth_coloring": (
                {str(k): v for k, v in coloring.items()} if coloring else None
            ),
            "prompt": build_prompt(nodes, edges, num_colors),
        })

    num_colorable = sum(1 for inst in instances if inst["is_colorable"])

    return {
        "metadata": {
            "min_nodes": min_nodes,
            "max_nodes": max_nodes,
            "epochs": epochs,
            "min_colors": min_colors,
            "max_colors": max_colors,
            "edge_probability": edge_probability,
            "seed": seed,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "num_colorable": num_colorable,
            "num_not_colorable": epochs - num_colorable,
        },
        "instances": instances,
    }


# ----------------------------------------------------------------
# CLI
# ----------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate graph coloring dataset")
    parser.add_argument("--min-nodes",  type=int,   default=3,    help="Min nodes per graph")
    parser.add_argument("--max-nodes",  type=int,   default=8,    help="Max nodes per graph")
    parser.add_argument("--epochs",     type=int,   default=100,  help="Number of instances")
    parser.add_argument("--min-colors", type=int,   default=2,    help="Min colors")
    parser.add_argument("--max-colors", type=int,   default=4,    help="Max colors")
    parser.add_argument("--edge-prob",  type=float, default=0.4,  help="Edge probability (0-1)")
    parser.add_argument("--seed",       type=int,   default=None, help="Random seed")
    parser.add_argument("--output",     type=str,   default="dataset.json")

    colorability = parser.add_mutually_exclusive_group()
    colorability.add_argument(
        "--force-colorable", action="store_true", default=False,
        help="Every instance must be k-colorable (re-generates until satisfied)",
    )
    colorability.add_argument(
        "--force-impossible", action="store_true", default=False,
        help="Every instance must NOT be k-colorable (re-generates until satisfied)",
    )

    args = parser.parse_args()

    print(
        f"Generating {args.epochs} instances "
        f"(nodes {args.min_nodes}–{args.max_nodes}, "
        f"colors {args.min_colors}–{args.max_colors}, "
        f"edge_prob={args.edge_prob}) ..."
    )

    force_colorable = (
        True  if args.force_colorable  else
        False if args.force_impossible else
        None
    )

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

    Path(args.output).write_text(json.dumps(dataset, indent=2))

    m = dataset["metadata"]
    print(f"Saved {m['epochs']} instances → {args.output}")
    print(f"  Colorable:     {m['num_colorable']}")
    print(f"  Not colorable: {m['num_not_colorable']}")


if __name__ == "__main__":
    main()
