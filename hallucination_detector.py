#!/usr/bin/env python3
"""
Hallucination Detector for Graph Coloring Chain-of-Thought

Parses LLM reasoning text and determines which edges the model believed
existed, then compares against the true graph to identify hallucinations.

Metrics produced:
  - Hallucinated edges  (believed but not real)
  - Missed edges        (real but never mentioned)
  - Correct edges       (believed and real)
  - Structural Fidelity Ratio (SFR) and weighted SFR
  - Structural claim accuracy (degree claims, graph-class claims)
  - Contradiction detection (same edge claimed both present and absent)
"""

import json
import re
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple


class HallucinationDetector:
    """Multi-heuristic structural hallucination detector for graph reasoning."""

    def __init__(
        self,
        true_edges: List[Tuple],
        true_nodes: List,
        confidence_threshold: float = 0.5,
    ):
        self.true_edges: Set[Tuple[str, str]] = set()
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)

        for u, v in true_edges:
            edge = tuple(sorted([str(u), str(v)]))
            self.true_edges.add(edge)
            self.adjacency[str(u)].add(str(v))
            self.adjacency[str(v)].add(str(u))

        self.true_nodes: Set[str] = set(str(n) for n in true_nodes)
        self.confidence_threshold = confidence_threshold

        self.true_degrees: Dict[str, int] = {
            node: len(self.adjacency[node])
            for node in self.true_nodes
        }

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def analyze(
        self,
        reasoning_text: str,
        coloring: Optional[List] = None,
        use_llm_parser: bool = False,
        llm_base_url: str = "http://10.0.2.2:11434",
        llm_model: str = "deepseek-r1:1.5b",
        llm_window_chars: int = 1500,
        llm_stride_chars: int = 800,
    ) -> Dict:
        """
        Parse reasoning_text and return hallucination analysis.

        Args:
            reasoning_text:  Raw chain-of-thought from the LLM.
            coloring:        Optional coloring list (reserved for future use).
            use_llm_parser:  If True, also send CoT chunks to an LLM to find
                             implied edges that regex patterns may miss.
                             Off by default.
            llm_base_url:    Ollama base URL for the LLM parser.
            llm_model:       Model to use for LLM-based edge extraction.
            llm_window_chars: Characters per sliding-window chunk.
            llm_stride_chars: Stride between chunk start positions.

        Returns:
            Dict with believed/hallucinated/missed/correct edge sets,
            confidence scores, contradictions, structural claims, and
            a summary sub-dict with all scalar metrics.
        """
        edge_evidence: Dict[Tuple, List[Dict]] = defaultdict(list)
        structural_claims: List[Dict] = []

        # Replace word-form numbers ("node one") with digits when nodes are numeric
        reasoning_text = self._normalize_word_numbers(reasoning_text)

        for sentence in self._split_sentences(reasoning_text):
            self._extract_explicit_patterns(sentence, edge_evidence)
            self._infer_from_structure_keywords(sentence, edge_evidence, structural_claims)
            self._extract_adjacency_lists(sentence, edge_evidence)
            self._infer_from_coloring_constraints(sentence, edge_evidence)
            self._infer_from_color_forcing(sentence, edge_evidence)
            self._extract_negative_edges(sentence, edge_evidence)
            self._extract_paths(sentence, edge_evidence)
            self._extract_cycle_sequences(sentence, edge_evidence)
            self._extract_mutual_adjacency(sentence, edge_evidence)
            self._extract_degree_claims(sentence, structural_claims)
            self._extract_graph_class_claims(sentence, structural_claims)

        # Optional LLM-based edge extraction (sliding window over full CoT)
        if use_llm_parser:
            self._infer_edges_via_llm(
                reasoning_text, edge_evidence,
                llm_base_url, llm_model,
                llm_window_chars, llm_stride_chars,
            )

        believed_data = self._aggregate_evidence(edge_evidence)
        believed = set(believed_data.keys())

        hallucinated = believed - self.true_edges
        missed = self.true_edges - believed
        correct = believed & self.true_edges

        contradictions = self._detect_contradictions(believed_data)

        # ---- SFR ----
        total_claimed = len(correct) + len(hallucinated)
        sfr = len(correct) / total_claimed if total_claimed > 0 else 1.0

        # ---- Weighted SFR ----
        correct_conf = sum(believed_data[e]["confidence"] for e in correct)
        total_conf = sum(abs(believed_data[e]["confidence"]) for e in believed)
        weighted_sfr = correct_conf / total_conf if total_conf > 0 else 1.0

        # ---- Structural claim accuracy ----
        valid_claims = sum(1 for c in structural_claims if c["valid"])
        structural_claim_accuracy = (
            valid_claims / len(structural_claims) if structural_claims else 1.0
        )

        return {
            "model_believed_edges": believed,
            "hallucinated_edges": hallucinated,
            "missed_edges": missed,
            "correct_edges": correct,
            "confidence_scores": {e: d["confidence"] for e, d in believed_data.items()},
            "evidence": {e: d["evidence"] for e, d in believed_data.items()},
            "contradictions": contradictions,
            "structural_claims": structural_claims,
            "summary": {
                "total_believed": len(believed),
                "total_true": len(self.true_edges),
                "num_hallucinated": len(hallucinated),
                "num_missed": len(missed),
                "num_correct": len(correct),
                "precision": len(correct) / len(believed) if believed else 0.0,
                "recall": len(correct) / len(self.true_edges) if self.true_edges else 0.0,
                "hallucination_rate": len(hallucinated) / len(believed) if believed else 0.0,
                "sfr": sfr,
                "weighted_sfr": weighted_sfr,
                "structural_claim_accuracy": structural_claim_accuracy,
                "num_contradictions": len(contradictions),
            },
        }

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------

    def _split_sentences(self, text: str) -> List[str]:
        return [s.strip() for s in re.split(r"[.!?]\s*", text) if s.strip()]

    def _normalize_node(self, node_str: str) -> str:
        node_str = str(node_str).strip()
        for prefix in ["node", "vertex", "v", "n"]:
            if node_str.lower().startswith(prefix):
                node_str = node_str[len(prefix):].strip()
        return node_str

    def _is_valid_node(self, node_str: str) -> bool:
        return self._normalize_node(node_str) in self.true_nodes

    def _normalize_edge(self, u: str, v: str) -> Tuple[str, str]:
        return tuple(sorted([self._normalize_node(u), self._normalize_node(v)]))

    _WORD_NUMBERS = {
        "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9",
    }

    def _normalize_word_numbers(self, text: str) -> str:
        """Replace English number words with digits (only when nodes are numeric)."""
        if not any(n.isdigit() for n in self.true_nodes):
            return text
        for word, digit in self._WORD_NUMBERS.items():
            text = re.sub(rf"\b{word}\b", digit, text, flags=re.IGNORECASE)
        return text

    def _near_graph_context(self, text: str) -> bool:
        keywords = [
            "edge", "node", "vertex", "adjacent", "connected",
            "neighbor", "graph", "path", "cycle",
            "linked", "link", "incident", "color", "colour",
            "conflict", "force", "touch", "border",
        ]
        text_lower = text.lower()
        return any(k in text_lower for k in keywords)

    # ----------------------------------------------------------------
    # Edge extraction — explicit patterns
    # ----------------------------------------------------------------

    def _extract_explicit_patterns(self, text: str, evidence: Dict) -> None:
        patterns = [
            # original patterns
            (r"\((?:node\s*)?(\w+)\s*,\s*(?:node\s*)?(\w+)\)", 0.9),
            (r"(?:edge\s+)?(\w+)\s*-+\s*(\w+)", 0.85),
            (r"(\w+)\s*(?:→|->)\s*(\w+)", 0.8),
            (r"edge\s+between\s+(?:node\s*)?(\w+)\s+and\s+(?:node\s*)?(\w+)", 0.9),
            (r"(?:node\s*)?(\w+)\s+(?:is\s+)?connected\s+to\s+(?:node\s*)?(\w+)", 0.85),
            (r"(?:nodes?\s*)?(\w+)\s+and\s+(\w+)\s+(?:are\s+)?connected", 0.8),
            (r"(?:node\s*)?(\w+)\s+(?:is\s+)?adjacent\s+to\s+(?:node\s*)?(\w+)", 0.85),
            # synonyms for "adjacent / connected"
            (r"(?:node\s*)?(\w+)\s+(?:is\s+)?linked\s+to\s+(?:node\s*)?(\w+)", 0.8),
            (r"(?:node\s*)?(\w+)\s+(?:touches?|borders?)\s+(?:node\s*)?(\w+)", 0.75),
            (r"(?:node\s*)?(\w+)\s+(?:is\s+)?incident\s+(?:to|with)\s+(?:node\s*)?(\w+)", 0.8),
            (r"(?:node\s*)?(\w+)\s+has\s+an?\s+edge\s+(?:to|with)\s+(?:node\s*)?(\w+)", 0.85),
            (r"(?:node\s*)?(\w+)\s+and\s+(?:node\s*)?(\w+)\s+share\s+an?\s+edge", 0.85),
            (r"(?:node\s*)?(\w+)\s+and\s+(?:node\s*)?(\w+)\s+(?:are\s+)?(?:linked|incident)", 0.8),
            (r"(?:there\s+is\s+)?an?\s+edge\s+(?:from\s+)?(?:node\s*)?(\w+)\s+(?:to\s+)?(?:node\s*)?(\w+)", 0.85),
        ]
        for pattern, confidence in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                if not self._near_graph_context(text):
                    continue
                u, v = match.group(1), match.group(2)
                if self._is_valid_node(u) and self._is_valid_node(v) and u != v:
                    edge = self._normalize_edge(u, v)
                    evidence[edge].append({
                        "source": "explicit",
                        "confidence": confidence,
                        "text": match.group(0),
                        "method": "pattern_match",
                    })

    # ----------------------------------------------------------------
    # Edge extraction — structural keywords (triangle, clique, …)
    # ----------------------------------------------------------------

    def _infer_from_structure_keywords(
        self,
        text: str,
        evidence: Dict,
        structural_claims: List[Dict],
    ) -> None:
        text_lower = text.lower()

        if any(kw in text_lower for kw in ["triangle", "3-cycle", "three-cycle", "c3", "c₃"]):
            mentioned = self._extract_nodes_from_text(text)
            if len(mentioned) == 3:
                for i in range(3):
                    for j in range(i + 1, 3):
                        edge = tuple(sorted([mentioned[i], mentioned[j]]))
                        evidence[edge].append({
                            "source": "structure",
                            "confidence": 0.8,
                            "text": text,
                            "method": "triangle_inference",
                        })

        if any(
            kw in text_lower
            for kw in ["complete", "clique", "fully connected", "all connected",
                       "pairwise connected", "mutually connected"]
        ):
            mentioned = self._extract_nodes_from_text(text)
            if len(mentioned) >= 2:
                for i in range(len(mentioned)):
                    for j in range(i + 1, len(mentioned)):
                        edge = tuple(sorted([mentioned[i], mentioned[j]]))
                        evidence[edge].append({
                            "source": "structure",
                            "confidence": 0.75,
                            "text": text,
                            "method": "clique_inference",
                        })

    # ----------------------------------------------------------------
    # Edge extraction — adjacency lists
    # ----------------------------------------------------------------

    def _extract_adjacency_lists(self, text: str, evidence: Dict) -> None:
        patterns = [
            r"(?:node\s*)?(\w+)\s+(?:is\s+)?connected\s+to\s+(.+)",
            r"(?:node\s*)?(\w+)(?:'s)?\s+neighbors?\s+(?:are|is|include[s]?|:)\s+(.+)",
            r"(?:node\s*)?(\w+)\s+(?:is\s+)?adjacent\s+to\s+(.+)",
            # new: "neighbors of X are ..."
            r"neighbors?\s+of\s+(?:node\s*)?(\w+)\s+(?:are|is|include[s]?|:)\s+(.+)",
            # new: "X connects to ..." / "X is linked to ..."
            r"(?:node\s*)?(\w+)\s+connects?\s+to\s+(.+)",
            r"(?:node\s*)?(\w+)\s+(?:is\s+)?linked\s+to\s+(.+)",
            # new: "X has edges to / neighbors ..."
            r"(?:node\s*)?(\w+)\s+has\s+(?:edges?\s+to|neighbors?|connections?\s+to)\s+(.+)",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                source = match.group(1)
                if not self._is_valid_node(source):
                    continue
                for target in self._extract_nodes_from_text(match.group(2)):
                    if target == self._normalize_node(source):
                        continue
                    edge = self._normalize_edge(source, target)
                    evidence[edge].append({
                        "source": "adjacency",
                        "confidence": 0.8,
                        "text": match.group(0),
                        "method": "adjacency_list",
                    })

    # ----------------------------------------------------------------
    # Edge extraction — coloring constraints
    # ----------------------------------------------------------------

    def _infer_from_coloring_constraints(self, text: str, evidence: Dict) -> None:
        positive_patterns = [
            r"(\w+)\s+and\s+(\w+)\s+must\s+have\s+different\s+colou?rs?",
            r"cannot\s+use\s+the\s+same\s+colou?r\s+for\s+(\w+)\s+and\s+(\w+)",
            # "X and Y need/require different colors"
            r"(\w+)\s+and\s+(\w+)\s+(?:need|require)\s+different\s+colou?rs?",
            # "X and Y cannot/must not be the same color"
            r"(\w+)\s+and\s+(\w+)\s+(?:cannot|can'?t|must\s+not)\s+(?:be\s+the\s+same\s+colou?r|share\s+(?:a\s+)?colou?r)",
            # "assign different colors to X and Y"
            r"(?:assign|give)\s+different\s+colou?rs?\s+to\s+(\w+)\s+and\s+(\w+)",
            # "X and Y must differ (in color)"
            r"(\w+)\s+and\s+(\w+)\s+must\s+differ",
        ]
        negative_patterns = [
            r"(\w+)\s+and\s+(\w+)\s+can\s+share\s+(?:the\s+same\s+)?colou?r",
            r"(\w+)\s+and\s+(\w+)\s+may\s+share\s+(?:the\s+same\s+)?colou?r",
            # "X and Y are not adjacent so they can share"
            r"(\w+)\s+and\s+(\w+)\s+(?:are\s+not\s+adjacent|have\s+no\s+edge)",
        ]
        for pattern in positive_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                u, v = match.group(1), match.group(2)
                if self._is_valid_node(u) and self._is_valid_node(v):
                    edge = self._normalize_edge(u, v)
                    evidence[edge].append({
                        "source": "coloring",
                        "confidence": 0.75,
                        "text": match.group(0),
                        "method": "color_constraint",
                    })
        for pattern in negative_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                u, v = match.group(1), match.group(2)
                if self._is_valid_node(u) and self._is_valid_node(v):
                    edge = self._normalize_edge(u, v)
                    evidence[edge].append({
                        "source": "inverse_coloring",
                        "confidence": -0.8,
                        "text": match.group(0),
                        "method": "inverse_color_constraint",
                    })

    # ----------------------------------------------------------------
    # Edge extraction — implicit edges from color-forcing language
    # ----------------------------------------------------------------

    def _infer_from_color_forcing(self, text: str, evidence: Dict) -> None:
        """
        Infer edges from language that implies adjacency through color conflict:

          conflict   "X conflicts with Y"
          force      "X forces Y to use a different color"
          color-since "Since X is Red, Y must be Blue"
          rules-out  "X rules out Red for Y"
          assignment "Assigning Red to X means Y cannot be Red"
        """
        # --- conflict / clash ---
        conflict_patterns = [
            (r"(?:node\s*)?(\w+)\s+conflicts?\s+with\s+(?:node\s*)?(\w+)", 0.8),
            (r"(?:node\s*)?(\w+)\s+and\s+(?:node\s*)?(\w+)\s+conflict", 0.8),
            (r"(?:node\s*)?(\w+)\s+clashes?\s+with\s+(?:node\s*)?(\w+)", 0.75),
        ]

        # --- force / prevent / restrict ---
        force_patterns = [
            (r"(?:node\s*)?(\w+)\s+forces?\s+(?:node\s*)?(\w+)\s+to", 0.7),
            (r"(?:node\s*)?(\w+)\s+prevents?\s+(?:node\s*)?(\w+)\s+from", 0.7),
            (r"(?:node\s*)?(\w+)\s+restricts?\s+(?:node\s*)?(\w+)", 0.65),
            (r"(?:node\s*)?(\w+)\s+blocks?\s+(?:node\s*)?(\w+)\s+from", 0.65),
        ]

        # --- "since / because X is <color>, Y must/cannot ..." ---
        color_since_patterns = [
            (
                r"(?:since|because|as|given\s+that)\s+(?:node\s*)?(\w+)"
                r"\s+(?:is|gets?|uses?|has|receives?)\s+\w+"
                r"\s*,\s*(?:node\s*)?(\w+)\s+(?:must|cannot|can'?t|needs?\s+to)",
                0.65,
            ),
            (
                r"(?:node\s*)?(\w+)\s+(?:is|gets?|has)\s+(?:colo(?:r|ur)\s+)?\w+"
                r"\s*,?\s+so\s+(?:node\s*)?(\w+)\s+(?:must|cannot|can'?t)",
                0.65,
            ),
        ]

        # --- "X rules out <color> for Y" / "assigning <color> to X means Y ..." ---
        rules_out_patterns = [
            (
                r"(?:node\s*)?(\w+)\s+rules?\s+out\s+\w+\s+(?:colo(?:r|ur)\s+)?(?:for|from)\s+(?:node\s*)?(\w+)",
                0.7,
            ),
            (
                r"(?:node\s*)?(\w+)\s+eliminates?\s+\w+\s+(?:for|from)\s+(?:node\s*)?(\w+)",
                0.65,
            ),
            (
                r"(?:assigning|giving)\s+\w+\s+to\s+(?:node\s*)?(\w+)"
                r"\s+(?:means?|forces?|requires?|implies?)\s+(?:node\s*)?(\w+)",
                0.65,
            ),
        ]

        for group in (conflict_patterns, force_patterns, color_since_patterns, rules_out_patterns):
            for pattern, confidence in group:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    u, v = match.group(1), match.group(2)
                    if (
                        self._is_valid_node(u)
                        and self._is_valid_node(v)
                        and u.lower() != v.lower()
                    ):
                        edge = self._normalize_edge(u, v)
                        evidence[edge].append({
                            "source": "color_forcing",
                            "confidence": confidence,
                            "text": match.group(0),
                            "method": "color_forcing_inference",
                        })

    # ----------------------------------------------------------------
    # Edge extraction — explicit negations
    # ----------------------------------------------------------------

    def _extract_negative_edges(self, text: str, evidence: Dict) -> None:
        patterns = [
            (r"no\s+edge\s+between\s+(\w+)\s+and\s+(\w+)", -0.9),
            (r"(\w+)\s+is\s+not\s+connected\s+to\s+(\w+)", -0.85),
            (r"(\w+)\s+and\s+(\w+)\s+are\s+not\s+(?:adjacent|neighbors?|connected)", -0.85),
        ]
        for pattern, confidence in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                u, v = match.group(1), match.group(2)
                if self._is_valid_node(u) and self._is_valid_node(v):
                    edge = self._normalize_edge(u, v)
                    evidence[edge].append({
                        "source": "negative",
                        "confidence": confidence,
                        "text": match.group(0),
                        "method": "explicit_negative",
                    })

    # ----------------------------------------------------------------
    # Edge extraction — paths
    # ----------------------------------------------------------------

    def _extract_paths(self, text: str, evidence: Dict) -> None:
        pattern = r"path\s+from\s+(\w+)\s+to\s+(\w+)\s+through\s+(.+)"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            start, end = match.group(1), match.group(2)
            intermediates = self._extract_nodes_from_text(match.group(3))
            nodes = [start] + intermediates + [end]
            for i in range(len(nodes) - 1):
                u, v = nodes[i], nodes[i + 1]
                if self._is_valid_node(u) and self._is_valid_node(v):
                    edge = self._normalize_edge(u, v)
                    evidence[edge].append({
                        "source": "path",
                        "confidence": 0.7,
                        "text": match.group(0),
                        "method": "path_inference",
                    })

    # ----------------------------------------------------------------
    # Edge extraction — cycle sequences like "cycle is 0-1-2-0"
    # ----------------------------------------------------------------

    def _extract_cycle_sequences(self, text: str, evidence: Dict) -> None:
        pattern = r"cycle\s+(?:is|of)?\s*((?:\w+-)+\w+)"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            nodes = match.group(1).split("-")
            for i in range(len(nodes) - 1):
                u, v = nodes[i], nodes[i + 1]
                if self._is_valid_node(u) and self._is_valid_node(v):
                    edge = self._normalize_edge(u, v)
                    evidence[edge].append({
                        "source": "cycle",
                        "confidence": 0.75,
                        "text": match.group(0),
                        "method": "cycle_sequence",
                    })

    # ----------------------------------------------------------------
    # Edge extraction — "A, B, C are mutually adjacent"
    # ----------------------------------------------------------------

    def _extract_mutual_adjacency(self, text: str, evidence: Dict) -> None:
        pattern = r"((?:\w+\s*,\s*)+\w+)\s+are\s+mutually\s+adjacent"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            nodes = [
                n for n in re.findall(r"\w+", match.group(1))
                if self._is_valid_node(n)
            ]
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    edge = self._normalize_edge(nodes[i], nodes[j])
                    evidence[edge].append({
                        "source": "mutual_adjacency",
                        "confidence": 0.8,
                        "text": match.group(0),
                        "method": "mutual_adjacency",
                    })

    # ----------------------------------------------------------------
    # Structural claims — degree
    # ----------------------------------------------------------------

    def _extract_degree_claims(self, text: str, structural_claims: List[Dict]) -> None:
        pattern = r"(\w+)\s+has\s+degree\s+(\d+)"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            node = self._normalize_node(match.group(1))
            if node not in self.true_nodes:
                continue
            claimed = int(match.group(2))
            structural_claims.append({
                "type": "degree_claim",
                "node": node,
                "claimed_degree": claimed,
                "true_degree": self.true_degrees[node],
                "valid": claimed == self.true_degrees[node],
            })

    # ----------------------------------------------------------------
    # Structural claims — graph class
    # ----------------------------------------------------------------

    def _extract_graph_class_claims(self, text: str, structural_claims: List[Dict]) -> None:
        text_lower = text.lower()

        if "bipartite" in text_lower:
            structural_claims.append({
                "type": "graph_class",
                "class": "bipartite",
                "valid": not self._contains_odd_cycle(),
            })

        if "tree" in text_lower:
            structural_claims.append({
                "type": "graph_class",
                "class": "tree",
                "valid": self._is_tree(),
            })

        if "complete graph" in text_lower:
            n = len(self.true_nodes)
            structural_claims.append({
                "type": "graph_class",
                "class": "complete_graph",
                "valid": len(self.true_edges) == n * (n - 1) // 2,
            })

    # ----------------------------------------------------------------
    # Graph property checks
    # ----------------------------------------------------------------

    def _contains_odd_cycle(self) -> bool:
        """True if the graph is not bipartite (contains an odd cycle).

        Uses BFS 2-coloring over all connected components.
        """
        color: Dict[str, int] = {}
        for start in self.true_nodes:
            if start in color:
                continue
            queue: deque = deque([start])
            color[start] = 0
            while queue:
                node = queue.popleft()
                for neighbor in self.adjacency[node]:
                    if neighbor not in color:
                        color[neighbor] = 1 - color[node]
                        queue.append(neighbor)
                    elif color[neighbor] == color[node]:
                        return True
        return False

    def _is_tree(self) -> bool:
        """True iff the graph is a tree (connected and has n-1 edges)."""
        n = len(self.true_nodes)
        if len(self.true_edges) != n - 1:
            return False
        if n == 0:
            return True
        start = next(iter(self.true_nodes))
        visited: Set[str] = {start}
        queue: deque = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in self.adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return len(visited) == n

    # ----------------------------------------------------------------
    # LLM-based edge extraction (optional, sliding window)
    # ----------------------------------------------------------------

    def _sliding_window_chunks(
        self,
        text: str,
        window_chars: int,
        stride_chars: int,
    ) -> List[str]:
        """Split text into overlapping chunks for the LLM parser."""
        if len(text) <= window_chars:
            return [text]
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = min(start + window_chars, len(text))
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start += stride_chars
        return chunks

    def _infer_edges_via_llm(
        self,
        text: str,
        evidence: Dict,
        base_url: str,
        model: str,
        window_chars: int,
        stride_chars: int,
    ) -> None:
        """
        Send each sliding-window chunk to an LLM and ask it to list implied
        edges as a JSON array.  Results are added to evidence with confidence
        0.7 and source "llm_parser".  Failures per chunk are silently skipped.
        """
        try:
            import requests as _requests
        except ImportError:
            return

        node_list = ", ".join(sorted(self.true_nodes))
        chunks = self._sliding_window_chunks(text, window_chars, stride_chars)

        for chunk_idx, chunk in enumerate(chunks):
            prompt = (
                "You are a graph-analysis assistant.\n"
                f"Valid nodes in this graph: {node_list}\n\n"
                "Reasoning excerpt:\n"
                "---\n"
                f"{chunk}\n"
                "---\n\n"
                "List every edge (pair of adjacent nodes) that this text "
                "explicitly states OR implies exists.\n"
                "Return ONLY a JSON array of two-element arrays, e.g. "
                "[[0,1],[2,3]].  If none, return [].\n"
                "Do not include any explanation."
            )

            try:
                resp = _requests.post(
                    f"{base_url}/api/generate",
                    json={"model": model, "prompt": prompt, "stream": False},
                    timeout=60,
                )
                resp.raise_for_status()
                raw = resp.json()["response"]

                # Strip <think> blocks before searching for JSON
                raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

                json_match = re.search(r"\[.*?\]", raw, re.DOTALL)
                if not json_match:
                    continue

                pairs = json.loads(json_match.group(0))

                for pair in pairs:
                    if not (isinstance(pair, list) and len(pair) == 2):
                        continue
                    u, v = str(pair[0]), str(pair[1])
                    if (
                        self._is_valid_node(u)
                        and self._is_valid_node(v)
                        and u != v
                    ):
                        edge = self._normalize_edge(u, v)
                        evidence[edge].append({
                            "source": "llm_parser",
                            "confidence": 0.7,
                            "text": f"[chunk {chunk_idx}] {chunk[:80]}…",
                            "method": "llm_sliding_window",
                        })

            except Exception:
                continue

    # ----------------------------------------------------------------
    # Contradiction detection
    # ----------------------------------------------------------------

    def _detect_contradictions(self, believed_data: Dict) -> List[Dict]:
        contradictions = []
        for edge, data in believed_data.items():
            pos = [ev for ev in data["evidence"] if ev["confidence"] > 0]
            neg = [ev for ev in data["evidence"] if ev["confidence"] < 0]
            if pos and neg:
                contradictions.append({
                    "edge": edge,
                    "positive_claims": pos,
                    "negative_claims": neg,
                })
        return contradictions

    # ----------------------------------------------------------------
    # Node extraction from free text
    # ----------------------------------------------------------------

    def _extract_nodes_from_text(self, text: str) -> List[str]:
        found: List[str] = []
        for node in self.true_nodes:
            pats = [
                rf"\b{re.escape(node)}\b",
                rf"\bnode\s+{re.escape(node)}\b",
                rf"\bvertex\s+{re.escape(node)}\b",
            ]
            if any(re.search(p, text, re.IGNORECASE) for p in pats):
                if node not in found:
                    found.append(node)
        return found

    # ----------------------------------------------------------------
    # Evidence aggregation
    # ----------------------------------------------------------------

    def _aggregate_evidence(self, edge_evidence: Dict) -> Dict:
        believed: Dict[Tuple, Dict] = {}
        for edge, ev_list in edge_evidence.items():
            total_conf = sum(ev["confidence"] for ev in ev_list)
            if total_conf >= self.confidence_threshold:
                believed[edge] = {
                    "confidence": total_conf,
                    "evidence": ev_list,
                    "positive_count": sum(1 for ev in ev_list if ev["confidence"] > 0),
                    "negative_count": sum(1 for ev in ev_list if ev["confidence"] < 0),
                }
        return believed


# ----------------------------------------------------------------
# Convenience wrapper
# ----------------------------------------------------------------

def detect_hallucinations(
    true_edges: List[Tuple],
    true_nodes: List,
    reasoning_text: str,
    confidence_threshold: float = 0.5,
) -> Dict:
    detector = HallucinationDetector(true_edges, true_nodes, confidence_threshold)
    return detector.analyze(reasoning_text)


# ----------------------------------------------------------------
# Example
# ----------------------------------------------------------------

if __name__ == "__main__":
    true_edges = [(0, 1), (1, 2), (2, 0)]
    true_nodes = [0, 1, 2]

    reasoning = """
    Nodes 0, 1, 2 are mutually adjacent.
    This is a bipartite graph.
    Node 0 has degree 3.
    0 and 2 can share the same color.
    The cycle is 0-1-2-0.
    """

    detector = HallucinationDetector(true_edges, true_nodes, confidence_threshold=0.5)
    result = detector.analyze(reasoning)

    print("=" * 70)
    print("BELIEVED EDGES :", result["model_believed_edges"])
    print("HALLUCINATED   :", result["hallucinated_edges"])
    print("MISSED         :", result["missed_edges"])
    print("CONTRADICTIONS :", result["contradictions"])
    print()
    print("STRUCTURAL CLAIMS")
    for claim in result["structural_claims"]:
        print(" ", claim)
    print()
    print("SUMMARY")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
