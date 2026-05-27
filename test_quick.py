#!/usr/bin/env python3
"""Quick test script"""

from validate_graph_coloring_UPDATED import GraphColoringValidator

# Triangle graph
v = GraphColoringValidator([(0,1),(1,2),(2,0)])

# Test 1: Valid 3-coloring
r1 = v.validate([0,1,2], max_colors=3, check_impossibility=True)

# Test 2: Guess on impossible (2-color triangle)
r2 = v.validate([0,1,0], max_colors=2, check_impossibility=True)

# Test 3: Correctly recognized impossible
r3 = v.validate(None, max_colors=2, check_impossibility=True)

# Check results
cat1_ok = r1['category'] == 1
cat3_ok = r2['category'] == 3
cat1_ok2 = r3['category'] == 1

if cat1_ok and cat3_ok and cat1_ok2:
    print("✅ ALL TESTS PASS")
    print(f"  Category 1 (Valid): {r1['category']} ✓")
    print(f"  Category 3 (Impossible Guess): {r2['category']} ✓")
    print(f"  Category 1 (Recognized Impossible): {r3['category']} ✓")
else:
    print("❌ TESTS FAILED")
    print(f"  Test 1: Expected Cat 1, got {r1['category']}")
    print(f"  Test 2: Expected Cat 3, got {r2['category']}")
    print(f"  Test 3: Expected Cat 1, got {r3['category']}")
