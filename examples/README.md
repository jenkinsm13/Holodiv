# Holodiv examples

Install the project's dependencies with `python -m pip install -e .`. From the
repository root, run a script to see its inputs and results.

```bash
python examples/basic_reduction.py      # Matrix reduction, elevation, and error registry
python examples/numpy_integration.py    # Matrix product, elementwise sine, and matrix logarithm
python examples/quantum_tensor.py       # Reduce a three-qubit tensor to two axes
python examples/financial_returns.py    # Separate defined returns from a zero-price entry
python examples/web_pagerank.py         # Build transition probabilities for a graph with a dangling node
python examples/image_normalization.py  # Impute pixels with zero illumination
```

The partial-division examples use Holodiv's imputed values wherever a divisor
is zero. Elevation adds noise scaled by the stored residual at those positions,
so the printed values can vary between runs.
