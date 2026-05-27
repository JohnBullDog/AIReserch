#!/usr/bin/env python3
"""
Graph Impossibility Checker
Validates whether a graph coloring problem is solvable with k colors.
"""

from collections import deque
from typing import List, Tuple, Dict, Optional, Set
from validate_graph_coloring_UPDATED import GraphColoringValidator


class GraphImpossibilityChecker:
    """
    Checks if a graph coloring problem is impossible given constraints.
    """
    
    def __init__(self, edges: List[Tuple]):
        """
        Initialize with edge list.
        
        Args:
            edges: List of (u, v) tuples (integers or strings)
        """
        self.validator = GraphColoringValidator(edges)
        self.edges = self.validator.edges  # Internal integer representation
        self.adj_list = self.validator.adj_list
        self.num_nodes = self.validator.num_nodes
    
    def is_impossible(self, max_colors: int) -> Dict:
        """
        Check if the graph is impossible to color with max_colors.
        
        Args:
            max_colors: Maximum number of colors allowed
        
        Returns:
            Dict with:
            {
                'impossible': bool,
                'reason': str,
                'chromatic_lower_bound': int,
                'evidence': dict  # Proof of impossibility
            }
        """
        result = {
            'impossible': False,
            'reason': None,
            'chromatic_lower_bound': 1,
            'evidence': {}
        }
        
        # Check 1: Empty graph
        if self.num_nodes == 0:
            result['chromatic_lower_bound'] = 0
            return result
        
        # Check 2: Is it bipartite? (2-colorable)
        is_bip, bipartite_coloring = self._is_bipartite()
        
        if is_bip:
            result['chromatic_lower_bound'] = 2 if len(self.edges) > 0 else 1
            if max_colors < result['chromatic_lower_bound']:
                result['impossible'] = True
                result['reason'] = f"Graph is bipartite (needs ≥2 colors) but max_colors={max_colors}"
                result['evidence'] = {'type': 'bipartite', 'proper_coloring': bipartite_coloring}
        else:
            # Not bipartite, so chromatic number ≥ 3
            result['chromatic_lower_bound'] = 3
            
            # Check 3: Find cliques (complete subgraphs)
            max_clique_size = self._find_max_clique_bound()
            result['chromatic_lower_bound'] = max(result['chromatic_lower_bound'], max_clique_size)
            
            if max_colors < result['chromatic_lower_bound']:
                result['impossible'] = True
                result['reason'] = f"Graph contains clique of size {max_clique_size} (needs ≥{max_clique_size} colors) but max_colors={max_colors}"
                result['evidence'] = {
                    'type': 'clique',
                    'clique_size': max_clique_size,
                    'requires_at_least': max_clique_size
                }
        
        # Check 4: Find odd cycles (if max_colors = 1 or 2)
        if max_colors <= 2 and not is_bip:
            odd_cycle = self._find_odd_cycle()
            if odd_cycle:
                result['impossible'] = True
                result['reason'] = f"Graph contains odd cycle (needs ≥3 colors) but max_colors={max_colors}"
                result['evidence'] = {
                    'type': 'odd_cycle',
                    'cycle': odd_cycle,
                    'cycle_length': len(odd_cycle)
                }
        
        return result
    
    def _is_bipartite(self) -> Tuple[bool, Optional[Dict]]:
        """
        Check if graph is bipartite using BFS 2-coloring.
        
        Returns:
            (is_bipartite, coloring_dict or None)
        """
        color = {}
        
        for start_node in self.adj_list.keys():
            if start_node in color:
                continue
            
            # BFS
            queue = deque([start_node])
            color[start_node] = 0
            
            while queue:
                node = queue.popleft()
                current_color = color[node]
                
                for neighbor in self.adj_list[node]:
                    if neighbor in color:
                        if color[neighbor] == current_color:
                            # Odd cycle found - not bipartite
                            return False, None
                    else:
                        color[neighbor] = 1 - current_color
                        queue.append(neighbor)
        
        # Convert internal indices back to original node names if needed
        if self.validator.use_named_nodes:
            color = {self.validator.idx_to_node[k]: v for k, v in color.items()}
        
        return True, color
    
    def _find_odd_cycle(self) -> Optional[List]:
        """
        Find an odd cycle in the graph using DFS.
        
        Returns:
            List of nodes forming odd cycle, or None
        """
        color = {}
        parent = {}
        
        def dfs(node, c):
            color[node] = c
            for neighbor in self.adj_list[node]:
                if neighbor not in color:
                    parent[neighbor] = node
                    cycle = dfs(neighbor, 1 - c)
                    if cycle:
                        return cycle
                elif color[neighbor] == color[node]:
                    # Found odd cycle - reconstruct it
                    cycle = [neighbor, node]
                    current = node
                    while current != neighbor and current in parent:
                        current = parent[current]
                        cycle.append(current)
                    
                    # Convert to original node names
                    if self.validator.use_named_nodes:
                        cycle = [self.validator.idx_to_node[n] for n in cycle]
                    return cycle
            return None
        
        for start_node in self.adj_list.keys():
            if start_node not in color:
                parent[start_node] = None
                cycle = dfs(start_node, 0)
                if cycle:
                    return cycle
        
        return None
    
    def _find_max_clique_bound(self) -> int:
        """
        Find a lower bound on chromatic number by finding large cliques.
        Uses greedy approach (not optimal, but fast).
        
        Returns:
            Size of largest clique found
        """
        max_clique_size = 1
        
        # Check each node's neighborhood for cliques
        for node in self.adj_list.keys():
            neighbors = self.adj_list[node]
            
            # Check if any pair of neighbors are connected (forms triangle)
            clique = {node}
            for neighbor in neighbors:
                # Check if neighbor is connected to all nodes in current clique
                is_connected_to_all = all(
                    n in self.adj_list[neighbor] or n == neighbor
                    for n in clique
                )
                if is_connected_to_all:
                    clique.add(neighbor)
            
            max_clique_size = max(max_clique_size, len(clique))
            
            # Early exit if we found a large clique
            if max_clique_size >= 5:
                break
        
        return max_clique_size
    
    def validate_with_impossibility(self, coloring, max_colors: int = None) -> Dict:
        """
        Validate coloring AND check if problem is impossible.
        
        Args:
            coloring: Coloring solution
            max_colors: Maximum colors allowed (inferred from coloring if None)
        
        Returns:
            Combined result with both validation and impossibility check
        """
        # Standard validation
        validation_result = self.validator.validate(coloring)
        
        # Infer max_colors from coloring if not provided
        if max_colors is None:
            if isinstance(coloring, dict):
                colors_used = set(coloring.values())
            else:
                colors_used = set(c for c in coloring if c is not None and c >= 0)
            max_colors = max(colors_used) + 1 if colors_used else 1
        
        # Check impossibility
        impossibility_result = self.is_impossible(max_colors)
        
        # Combine results
        return {
            **validation_result,
            'impossibility_check': impossibility_result,
            'is_impossible': impossibility_result['impossible']
        }


# Convenience function
def check_if_impossible(edges: List[Tuple], max_colors: int) -> Dict:
    """
    Quick check if a graph is impossible to color with max_colors.
    
    Args:
        edges: Edge list
        max_colors: Maximum colors allowed
    
    Returns:
        Impossibility check result
    """
    checker = GraphImpossibilityChecker(edges)
    return checker.is_impossible(max_colors)


if __name__ == "__main__":
    print("=" * 70)
    print("GRAPH IMPOSSIBILITY CHECKER - EXAMPLES")
    print("=" * 70)
    
    # Example 1: Triangle with 2 colors (IMPOSSIBLE)
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Triangle with max 2 colors (IMPOSSIBLE)")
    print("=" * 70)
    edges = [(0, 1), (1, 2), (2, 0)]
    checker = GraphImpossibilityChecker(edges)
    result = checker.is_impossible(max_colors=2)
    
    print(f"\nGraph: Triangle (3 nodes, 3 edges)")
    print(f"Max colors allowed: 2")
    print(f"\nResult:")
    print(f"  Impossible: {result['impossible']}")
    print(f"  Reason: {result['reason']}")
    print(f"  Chromatic lower bound: {result['chromatic_lower_bound']}")
    print(f"  Evidence: {result['evidence']}")
    
    # Example 2: Bipartite graph with 1 color (IMPOSSIBLE)
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Bipartite graph with max 1 color (IMPOSSIBLE)")
    print("=" * 70)
    edges = [(0, 1), (2, 3)]
    checker = GraphImpossibilityChecker(edges)
    result = checker.is_impossible(max_colors=1)
    
    print(f"\nGraph: Two disconnected edges")
    print(f"Max colors allowed: 1")
    print(f"\nResult:")
    print(f"  Impossible: {result['impossible']}")
    print(f"  Reason: {result['reason']}")
    print(f"  Chromatic lower bound: {result['chromatic_lower_bound']}")
    
    # Example 3: Bipartite graph with 2 colors (POSSIBLE)
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Bipartite graph with max 2 colors (POSSIBLE)")
    print("=" * 70)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]  # Square (4-cycle)
    checker = GraphImpossibilityChecker(edges)
    result = checker.is_impossible(max_colors=2)
    
    print(f"\nGraph: Square (4-cycle)")
    print(f"Max colors allowed: 2")
    print(f"\nResult:")
    print(f"  Impossible: {result['impossible']}")
    print(f"  Reason: {result['reason']}")
    print(f"  Chromatic lower bound: {result['chromatic_lower_bound']}")
    
    # Example 4: Complete graph K4 with 3 colors (IMPOSSIBLE)
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Complete graph K4 with max 3 colors (IMPOSSIBLE)")
    print("=" * 70)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    checker = GraphImpossibilityChecker(edges)
    result = checker.is_impossible(max_colors=3)
    
    print(f"\nGraph: K4 (complete graph on 4 nodes)")
    print(f"Max colors allowed: 3")
    print(f"\nResult:")
    print(f"  Impossible: {result['impossible']}")
    print(f"  Reason: {result['reason']}")
    print(f"  Chromatic lower bound: {result['chromatic_lower_bound']}")
    print(f"  Evidence: {result['evidence']}")
    
    # Example 5: Named nodes - Academic triangle with 2 colors
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Named nodes - Academic triangle with max 2 colors")
    print("=" * 70)
    edges = [("AuthorA", "AuthorB"), ("AuthorB", "AuthorC"), ("AuthorC", "AuthorA")]
    checker = GraphImpossibilityChecker(edges)
    result = checker.is_impossible(max_colors=2)
    
    print(f"\nGraph: Triangle with named nodes")
    print(f"Max colors allowed: 2")
    print(f"\nResult:")
    print(f"  Impossible: {result['impossible']}")
    print(f"  Reason: {result['reason']}")
    print(f"  Evidence: {result['evidence']}")
    
    # Example 6: Validate with impossibility check
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Combined validation + impossibility check")
    print("=" * 70)
    edges = [(0, 1), (1, 2), (2, 0)]  # Triangle
    coloring = [0, 1, 0]  # Invalid 2-coloring attempt
    
    checker = GraphImpossibilityChecker(edges)
    result = checker.validate_with_impossibility(coloring, max_colors=2)
    
    print(f"\nGraph: Triangle")
    print(f"Coloring attempt: {coloring} (2 colors)")
    print(f"\nValidation result:")
    print(f"  Valid: {result['valid']}")
    print(f"  Violations: {result['violations']}")
    print(f"\nImpossibility check:")
    print(f"  Is impossible: {result['is_impossible']}")
    print(f"  Reason: {result['impossibility_check']['reason']}")
