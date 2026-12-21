from index import load_index
from boolean import boolean_search

index = load_index()

tests = [
    "wing",
    "wing AND slipstream",
    "wing OR slipstream",
    "wing AND NOT slipstream",
    '"boundary layer"',
    '"boundary layer" AND NOT "flat plate"',
    '"layer boundary"',
    "(wing OR slipstream) AND propeller",
]
for q in tests:
    result = boolean_search(index, q)
    print(f"{q:45} -> {len(result):4} docs  first: {result[:5]}")