#!/usr/bin/env python3
"""
High-Performance Graph Coloring Dataset Validator
Optimized for training loops with batched validation and minimal overhead.
"""

import json
import numpy as np
from typing import List, Tuple, Dict, Union
from pathlib import Path
from validate_graph_coloring_UPDATED import GraphColoringValidator


class DatasetValidator:
    """Efficient validator for graph coloring datasets."""
    
    def __init__(self, dataset_path: str = None):
        """
        Initialize with optional dataset path.
        
        Args:
            dataset_path: Path to dataset directory or JSON file
        """
        self.dataset_path = dataset_path
        self.validators = {}  # Cache validators by graph_id
        
    def validate_dataset(self, graphs: List[Dict], colorings: List[List[int]], 
                        cache_validators: bool = True,
                        check_impossibility: bool = False,
                        max_colors: int = None) -> Dict:
        """
        Validate entire dataset efficiently.
        
        Args:
            graphs: List of graph dicts with 'edges' key
            colorings: List of coloring solutions (parallel to graphs)
            cache_validators: Whether to cache validators for reuse
            check_impossibility: Whether to check if any graphs are impossible
            max_colors: Max colors allowed (for impossibility check)
        
        Returns:
            Dict with aggregate statistics and per-instance results
        """
        assert len(graphs) == len(colorings), "Graphs and colorings must have same length"
        
        results = []
        category_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        total_violations = 0
        colors_used_list = []
        
        for i, (graph, coloring) in enumerate(zip(graphs, colorings)):
            graph_id = graph.get('id', i)
            edges = graph['edges']
            
            # Use cached validator if available
            if cache_validators and graph_id in self.validators:
                validator = self.validators[graph_id]
            else:
                validator = GraphColoringValidator(edges)
                if cache_validators:
                    self.validators[graph_id] = validator
            
            # Infer max_colors if needed
            if check_impossibility and max_colors is None:
                if coloring is not None and coloring != "N/A":
                    if isinstance(coloring, dict):
                        colors_in_solution = set(c for c in coloring.values() if c is not None and c >= 0)
                    else:
                        colors_in_solution = set(c for c in coloring if c is not None and c >= 0)
                    inferred_max = max(colors_in_solution) + 1 if colors_in_solution else 1
                else:
                    inferred_max = max_colors
            else:
                inferred_max = max_colors
            
            result = validator.validate(coloring, max_colors=inferred_max, 
                                       check_impossibility=check_impossibility)
            results.append(result)
            
            # Count by category
            category = result.get('category', 2)
            category_counts[category] = category_counts.get(category, 0) + 1
            
            total_violations += len(result['violations'])
            colors_used_list.append(result['num_colors_used'])
        
        output = {
            'num_instances': len(graphs),
            'category_1_valid': category_counts[1],
            'category_2_invalid': category_counts[2],
            'category_3_impossible_guess': category_counts[3],
            'category_4_false_impossible': category_counts[4],
            'accuracy': category_counts[1] / len(graphs) if graphs else 0.0,
            'total_violations': total_violations,
            'avg_colors_used': np.mean(colors_used_list) if colors_used_list else 0.0,
            'min_colors_used': min(colors_used_list) if colors_used_list else 0,
            'max_colors_used': max(colors_used_list) if colors_used_list else 0,
            'per_instance_results': results
        }
        
        return output
    
    def validate_from_arrays(self, edge_lists: List[List[Tuple[int, int]]], 
                            colorings: List[List[int]]) -> Dict:
        """
        Validate from raw edge lists and colorings (NumPy-friendly).
        
        Args:
            edge_lists: List of edge lists
            colorings: List of colorings
        
        Returns:
            Validation statistics
        """
        graphs = [{'edges': edges, 'id': i} for i, edges in enumerate(edge_lists)]
        return self.validate_dataset(graphs, colorings)
    
    def load_and_validate(self, graph_file: str, coloring_file: str) -> Dict:
        """
        Load graphs and colorings from files and validate.
        
        Supported formats:
        - JSON: {'graphs': [...], 'colorings': [...]}
        - JSONL: One JSON object per line
        - Separate files: graph_file has edges, coloring_file has colors
        """
        # Try JSON format first
        try:
            with open(graph_file, 'r') as f:
                data = json.load(f)
            
            if 'graphs' in data and 'colorings' in data:
                return self.validate_dataset(data['graphs'], data['colorings'])
        except:
            pass
        
        # Try loading separately (single instance)
        from validate_graph_coloring_UPDATED import load_edge_list, load_coloring
        
        edges = load_edge_list(graph_file)
        coloring = load_coloring(coloring_file)
        
        validator = GraphColoringValidator(edges)
        result = validator.validate(coloring)
        
        return {
            'num_instances': 1,
            'valid_count': 1 if result['valid'] else 0,
            'accuracy': 1.0 if result['valid'] else 0.0,
            'total_violations': len(result['violations']),
            'per_instance_results': [result]
        }
    
    def get_metrics_for_logging(self, results: Dict) -> Dict:
        """
        Extract metrics suitable for logging during training.
        
        Returns:
            Dict with keys: accuracy, valid_rate, avg_violations, avg_colors
        """
        return {
            'coloring_accuracy': results['accuracy'],
            'valid_colorings': results['category_1_valid'],
            'total_violations': results['total_violations'],
            'avg_violations': results['total_violations'] / results['num_instances'],
            'avg_colors': results['avg_colors_used'],
            'min_colors': results['min_colors_used'],
            'max_colors': results['max_colors_used'],
        }


def example_training_loop():
    """Example of how to use in a training loop."""
    print("=== Training Loop Example ===\n")
    
    # Simulate dataset
    graphs = [
        {'id': 0, 'edges': [(0, 1), (1, 2), (2, 0)]},  # Triangle
        {'id': 1, 'edges': [(0, 1), (1, 2), (2, 3), (3, 0)]},  # Square
        {'id': 2, 'edges': [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]},  # Pentagon
    ]
    
    # Simulate model predictions over epochs
    predictions_by_epoch = [
        # Epoch 1: Poor predictions
        [
            [0, 0, 0],  # Invalid (triangle needs 3 colors)
            [0, 0, 1, 1],  # Invalid (square can be 2-colored but this is wrong)
            [0, 1, 0, 1, 0],  # Invalid
        ],
        # Epoch 2: Better predictions
        [
            [0, 1, 2],  # Valid
            [0, 1, 0, 1],  # Valid
            [0, 1, 0, 1, 2],  # Valid
        ],
    ]
    
    validator = DatasetValidator()
    
    for epoch, predictions in enumerate(predictions_by_epoch, 1):
        print(f"Epoch {epoch}:")
        results = validator.validate_dataset(graphs, predictions, cache_validators=True)
        metrics = validator.get_metrics_for_logging(results)
        
        print(f"  Accuracy: {metrics['coloring_accuracy']:.2%}")
        print(f"  Valid colorings: {metrics['valid_colorings']}/{results['num_instances']}")
        print(f"  Avg violations: {metrics['avg_violations']:.2f}")
        print(f"  Avg colors used: {metrics['avg_colors']:.2f}")
        print()


def benchmark_validation_speed():
    """Benchmark validation performance."""
    import time
    
    print("=== Performance Benchmark ===\n")
    
    # Generate random graphs
    np.random.seed(42)
    num_graphs = 1000
    max_nodes = 50
    
    graphs = []
    colorings = []
    
    for i in range(num_graphs):
        num_nodes = np.random.randint(10, max_nodes)
        num_edges = np.random.randint(num_nodes, num_nodes * 3)
        
        edges = []
        for _ in range(num_edges):
            u = np.random.randint(0, num_nodes)
            v = np.random.randint(0, num_nodes)
            if u != v:
                edges.append((u, v))
        
        graphs.append({'id': i, 'edges': edges})
        
        # Random coloring
        coloring = np.random.randint(0, 10, size=num_nodes).tolist()
        colorings.append(coloring)
    
    validator = DatasetValidator()
    
    # Benchmark
    start = time.time()
    results = validator.validate_dataset(graphs, colorings, cache_validators=True)
    elapsed = time.time() - start
    
    print(f"Validated {num_graphs} graphs in {elapsed:.3f}s")
    print(f"Throughput: {num_graphs/elapsed:.1f} graphs/second")
    print(f"Accuracy: {results['accuracy']:.2%}")
    print(f"Avg colors: {results['avg_colors_used']:.2f}")


if __name__ == "__main__":
    example_training_loop()
    print()
    benchmark_validation_speed()
