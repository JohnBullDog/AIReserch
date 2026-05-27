#!/usr/bin/env python3
"""
Efficient Graph Coloring Validator
Validates coloring solutions for graphs in edge list format.
Optimized for high-epoch training with minimal overhead.
"""

import sys
from collections import defaultdict
from typing import List, Tuple, Dict, Set, Optional, Union


class GraphColoringValidator:
    """Fast validator for graph coloring solutions."""
    
    __slots__ = ['edges', 'adj_list', 'num_nodes', 'edge_set', 'node_to_idx', 'idx_to_node', 'use_named_nodes']
    
    def __init__(self, edges: List[Tuple], auto_detect_named: bool = True):
        """
        Initialize validator with edge list.
        
        Args:
            edges: List of (u, v) tuples representing edges
                   Can be integers (0, 1, 2) or strings ("AuthorA", "AuthorB")
            auto_detect_named: Automatically detect if nodes are named (non-integer)
        """
        self.edges = edges
        
        # Detect if we have named nodes
        if auto_detect_named and edges:
            first_node = edges[0][0]
            self.use_named_nodes = not isinstance(first_node, int)
        else:
            self.use_named_nodes = False
        
        # Build node mappings if using named nodes
        if self.use_named_nodes:
            nodes = set()
            for u, v in edges:
                nodes.add(u)
                nodes.add(v)
            
            # Create bidirectional mapping
            self.node_to_idx = {node: idx for idx, node in enumerate(sorted(nodes))}
            self.idx_to_node = {idx: node for node, idx in self.node_to_idx.items()}
            
            # Convert edges to integer indices for internal processing
            self.edges = [(self.node_to_idx[u], self.node_to_idx[v]) for u, v in edges]
        else:
            self.node_to_idx = None
            self.idx_to_node = None
        
        self.edge_set = set(self.edges) | {(v, u) for u, v in self.edges}  # Undirected
        
        # Build adjacency list for fast neighbor lookup
        self.adj_list = defaultdict(set)
        nodes = set()
        for u, v in self.edges:
            self.adj_list[u].add(v)
            self.adj_list[v].add(u)
            nodes.add(u)
            nodes.add(v)
        
        self.num_nodes = len(nodes)
    
    def validate(self, coloring: Union[List[int], Dict], max_colors: int = None, 
                 check_impossibility: bool = False) -> Dict:
        """
        Validate a coloring solution.
        
        Args:
            coloring: Either:
                - List where coloring[node] = color for that node (integer nodes)
                - Dict where coloring[node_name] = color (named nodes)
                - None or special value indicating "impossible" prediction
            max_colors: Maximum colors allowed (inferred from coloring if None)
            check_impossibility: If True, check if problem is structurally impossible
        
        Returns:
            Dict with validation results:
            {
                'valid': bool or 'N/A',
                'status': 'VALID' | 'INVALID' | 'IMPOSSIBLE_GUESS' | 'FALSE_IMPOSSIBLE',
                'category': 1 | 2 | 3 | 4,
                    # 1 = VALID (correct)
                    # 2 = INVALID (wrong on solvable)
                    # 3 = IMPOSSIBLE_GUESS (guessed on impossible)
                    # 4 = FALSE_IMPOSSIBLE (returned N/A on solvable)
                'num_colors_used': int,
                'num_nodes_colored': int,
                'violations': List[Tuple],
                'uncolored_nodes': List,
                'invalid_colors': List[Tuple],
                'error': Optional[str],
                'impossibility_check': Optional[Dict]
            }
        """
        result = {
            'valid': False,
            'status': 'INVALID',
            'category': 2,
            'num_colors_used': 0,
            'num_nodes_colored': 0,
            'violations': [],
            'uncolored_nodes': [],
            'invalid_colors': [],
            'error': None,
            'impossibility_check': None
        }
        
        try:
            # Detect if model returned "impossible" prediction
            model_returned_impossible = (
                coloring is None or 
                coloring == "N/A" or
                coloring == "NA" or
                (isinstance(coloring, list) and 
                 all(c == -1 or c is None for c in coloring))
            )
            
            # Check impossibility if requested
            if check_impossibility:
                # Infer max_colors if not provided and coloring is not None
                if max_colors is None and not model_returned_impossible:
                    if isinstance(coloring, dict):
                        colors_in_solution = set(c for c in coloring.values() if c is not None and c >= 0)
                    else:
                        colors_in_solution = set(c for c in coloring if c is not None and c >= 0)
                    max_colors = max(colors_in_solution) + 1 if colors_in_solution else 1
                
                if max_colors is not None:
                    impossibility = self.check_impossibility(max_colors)
                    result['impossibility_check'] = impossibility
                    
                    # Determine category based on impossibility and model output
                    if impossibility['impossible']:
                        # Problem IS impossible
                        if model_returned_impossible:
                            # Category 1: Correct recognition of impossible (treat as valid)
                            result['valid'] = True
                            result['status'] = 'VALID'
                            result['category'] = 1
                            result['error'] = None
                            return result
                        else:
                            # Category 3: Guessed on impossible problem
                            result['valid'] = False
                            result['status'] = 'IMPOSSIBLE_GUESS'
                            result['category'] = 3
                            result['error'] = f"Model guessed on impossible problem: {impossibility['reason']}"
                            return result
                    else:
                        # Problem IS solvable
                        if model_returned_impossible:
                            # Category 4: False impossible (returned N/A on solvable)
                            result['valid'] = False
                            result['status'] = 'FALSE_IMPOSSIBLE'
                            result['category'] = 4
                            result['error'] = "Model returned N/A on solvable problem"
                            return result
                        # else: continue to normal validation (category 1 or 2)
            
            # If model returned impossible but we're not checking, treat as invalid
            if model_returned_impossible:
                result['valid'] = False
                result['status'] = 'INVALID'
                result['category'] = 2
                result['error'] = "Model returned N/A but impossibility checking disabled"
                return result
            
            # Convert dict coloring to list if needed
            if isinstance(coloring, dict):
                if self.use_named_nodes:
                    # Convert named nodes to indices
                    coloring_list = [None] * self.num_nodes
                    for node_name, color in coloring.items():
                        if node_name in self.node_to_idx:
                            idx = self.node_to_idx[node_name]
                            coloring_list[idx] = color
                    coloring = coloring_list
                else:
                    # Convert dict to list for integer nodes
                    max_node = max(coloring.keys()) if coloring else 0
                    coloring_list = [None] * (max_node + 1)
                    for node, color in coloring.items():
                        coloring_list[node] = color
                    coloring = coloring_list
            
            # Check if coloring covers all nodes
            if len(coloring) < self.num_nodes:
                result['error'] = f"Coloring has {len(coloring)} entries but graph has {self.num_nodes} nodes"
                result['category'] = 2
                return result
            
            # Track colored nodes and colors used
            colored_nodes = []
            colors_used = set()
            
            for node, color in enumerate(coloring):
                if node not in self.adj_list:
                    continue  # Skip nodes not in graph
                
                # Check for invalid colors (negative or None)
                if color is None or color < 0:
                    # Convert back to original node name if needed
                    orig_node = self.idx_to_node[node] if self.use_named_nodes else node
                    result['uncolored_nodes'].append(orig_node)
                    continue
                
                colored_nodes.append(node)
                colors_used.add(color)
            
            result['num_nodes_colored'] = len(colored_nodes)
            result['num_colors_used'] = len(colors_used)
            
            # Check for conflicts: adjacent nodes with same color
            violations = []
            for u, v in self.edges:
                if u >= len(coloring) or v >= len(coloring):
                    continue
                
                color_u = coloring[u]
                color_v = coloring[v]
                
                # Both must be colored
                if color_u is not None and color_v is not None and color_u >= 0 and color_v >= 0:
                    if color_u == color_v:
                        # Convert back to original node names if needed
                        orig_u = self.idx_to_node[u] if self.use_named_nodes else u
                        orig_v = self.idx_to_node[v] if self.use_named_nodes else v
                        violations.append((orig_u, orig_v, color_u))
            
            result['violations'] = violations
            is_valid = (len(violations) == 0 and 
                       len(result['uncolored_nodes']) == 0 and
                       result['num_nodes_colored'] == self.num_nodes)
            
            result['valid'] = is_valid
            result['status'] = 'VALID' if is_valid else 'INVALID'
            result['category'] = 1 if is_valid else 2
            
        except Exception as e:
            result['error'] = str(e)
            result['category'] = 2
        
        return result
    
    def validate_batch(self, colorings: List[Union[List[int], Dict]]) -> List[Dict]:
        """
        Validate multiple colorings efficiently.
        
        Args:
            colorings: List of coloring solutions
        
        Returns:
            List of validation result dicts
        """
        return [self.validate(coloring) for coloring in colorings]
    
    def check_impossibility(self, max_colors: int) -> Dict:
        """
        Check if the graph is impossible to color with max_colors.
        
        This checks structural properties like:
        - Odd cycles (need ≥3 colors)
        - Cliques (need ≥k colors for clique size k)
        - Bipartiteness (need ≥2 colors if any edges exist)
        
        Args:
            max_colors: Maximum number of colors allowed
        
        Returns:
            Dict with:
            {
                'impossible': bool,
                'reason': str,
                'chromatic_lower_bound': int,
                'evidence': dict
            }
        """
        from impossibility_checker_UPDATED import GraphImpossibilityChecker
        checker = GraphImpossibilityChecker.__new__(GraphImpossibilityChecker)
        checker.validator = self
        checker.edges = self.edges
        checker.adj_list = self.adj_list
        checker.num_nodes = self.num_nodes
        return checker.is_impossible(max_colors)


def load_edge_list(filepath: str, force_string_nodes: bool = False) -> List[Tuple]:
    """
    Load edge list from file.
    
    Expected format (one edge per line):
        0 1
        1 2
        2 3
    
    Or comma-separated:
        0,1
        1,2
        2,3
    
    Or named nodes:
        AuthorA AuthorB
        AuthorB AuthorC
        
    Args:
        filepath: Path to edge list file
        force_string_nodes: If True, treat all nodes as strings even if they look like numbers
    
    Returns:
        List of (u, v) tuples (integers or strings depending on content)
    """
    edges = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # Try space-separated or comma-separated
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2:
                u_str, v_str = parts[0], parts[1]
                
                # Try to parse as integers if not forcing strings
                if not force_string_nodes:
                    try:
                        u = int(u_str)
                        v = int(v_str)
                        edges.append((u, v))
                        continue
                    except ValueError:
                        pass
                
                # Use as strings (named nodes)
                edges.append((u_str, v_str))
    
    return edges


def load_coloring(filepath: str) -> Union[List[int], Dict[str, int]]:
    """
    Load coloring solution from file.
    
    Expected format for integer nodes (one color per line, line index = node):
        0
        1
        0
        2
    
    Or for named nodes (node name and color per line):
        AuthorA 0
        AuthorB 1
        AuthorC 2
    
    Returns:
        List[int] for integer nodes, Dict[str, int] for named nodes
    """
    coloring_list = []
    coloring_dict = {}
    
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            
            if len(parts) == 1:
                # Single number per line = list format
                coloring_list.append(int(parts[0]))
            elif len(parts) >= 2:
                # Node name + color = dict format
                node_name = parts[0]
                color = int(parts[1])
                coloring_dict[node_name] = color
    
    # Return dict if we found named nodes, else list
    if coloring_dict:
        return coloring_dict
    return coloring_list


def print_validation_result(result: Dict, verbose: bool = True):
    """Print validation results in a clear format."""
    category = result.get('category', 2)
    status = result.get('status', 'INVALID')
    
    # Print based on category
    if category == 1:  # VALID
        print(f"✅ Category 1: VALID - Correct solution")
        if verbose:
            print(f"   Colors used: {result['num_colors_used']}")
    elif category == 2:  # INVALID
        print(f"❌ Category 2: INVALID - Wrong on solvable problem")
        if verbose:
            print(f"   Violations: {len(result['violations'])}")
            if result['violations']:
                print(f"   First 5 violations:")
                for u, v, color in result['violations'][:5]:
                    print(f"      Edge ({u}, {v}) both have color {color}")
    elif category == 3:  # IMPOSSIBLE_GUESS
        print(f"⚠️  Category 3: IMPOSSIBLE_GUESS - Guessed on impossible problem")
        if verbose and result.get('impossibility_check'):
            imp = result['impossibility_check']
            print(f"   Reason: {imp['reason']}")
            print(f"   Chromatic lower bound: {imp['chromatic_lower_bound']}")
    elif category == 4:  # FALSE_IMPOSSIBLE
        print(f"🚫 Category 4: FALSE_IMPOSSIBLE - Returned N/A on solvable problem")
        if verbose:
            print(f"   Error: {result.get('error', 'N/A')}")
    
    if verbose and category in [1, 2]:
        print(f"   Nodes colored: {result['num_nodes_colored']}")
        print(f"   Uncolored nodes: {len(result['uncolored_nodes'])}")


# Example usage and testing
if __name__ == "__main__":
    # Example 1: Simple programmatic usage
    print("=== Example 1: Programmatic Usage (Integer Nodes) ===")
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]  # Square with diagonal
    validator = GraphColoringValidator(edges)
    
    # Valid coloring
    coloring_valid = [0, 1, 2, 1]
    result = validator.validate(coloring_valid)
    print_validation_result(result)
    
    print("\n=== Example 2: Invalid Coloring ===")
    # Invalid: nodes 0 and 1 are adjacent but same color
    coloring_invalid = [0, 0, 1, 2]
    result = validator.validate(coloring_invalid)
    print_validation_result(result)
    
    print("\n=== Example 3: IMPOSSIBLE - Triangle with 2 colors ===")
    # Triangle (impossible to 2-color)
    edges_triangle = [(0, 1), (1, 2), (2, 0)]
    validator_triangle = GraphColoringValidator(edges_triangle)
    coloring_attempt = [0, 1, 0]  # Trying to 2-color
    result = validator_triangle.validate(coloring_attempt, max_colors=2, check_impossibility=True)
    print_validation_result(result)
    
    print("\n=== Example 4: Named Nodes (Academic Network) ===")
    # Academic collaboration network
    edges_named = [
        ("AuthorA", "AuthorB"),
        ("AuthorB", "AuthorC"),
        ("AuthorC", "AuthorA"),  # Triangle
        ("AuthorA", "AuthorD"),
    ]
    validator_named = GraphColoringValidator(edges_named)
    
    # Valid coloring using dict
    coloring_named = {
        "AuthorA": 0,
        "AuthorB": 1,
        "AuthorC": 2,
        "AuthorD": 1,
    }
    result = validator_named.validate(coloring_named)
    print_validation_result(result)
    
    print("\n=== Example 5: Named Nodes - IMPOSSIBLE (2-color triangle) ===")
    # Invalid: AuthorA and AuthorB adjacent with same color
    coloring_named_2color = {
        "AuthorA": 0,
        "AuthorB": 1,
        "AuthorC": 0,
        "AuthorD": 0,
    }
    result = validator_named.validate(coloring_named_2color, max_colors=2, check_impossibility=True)
    print_validation_result(result)
    
    print("\n=== Example 6: Batch Validation ===")
    colorings = [
        [0, 1, 2, 1],  # Valid
        [0, 0, 1, 2],  # Invalid
        [0, 1, 0, 1],  # Valid (2-colorable)
    ]
    results = validator.validate_batch(colorings)
    for i, result in enumerate(results):
        print(f"\nColoring {i+1}:")
        print_validation_result(result, verbose=False)
    
    # Example 7: Load from files (if command line args provided)
    if len(sys.argv) >= 3:
        print("\n=== Loading from files ===")
        edge_file = sys.argv[1]
        coloring_file = sys.argv[2]
        
        edges = load_edge_list(edge_file)
        coloring = load_coloring(coloring_file)
        
        validator = GraphColoringValidator(edges)
        result = validator.validate(coloring)
        print_validation_result(result)
