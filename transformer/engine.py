"""Small, deterministic numerical demonstrations for Transformer education.

These are educational calculations, not trained GPT weights or model inference.
"""
import re
import numpy as np


def tokenize_text(text: str) -> dict:
    """A transparent regex tokenizer; deliberately not GPT BPE."""
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    vocabulary = {}
    ids = []
    for token in tokens:
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
        ids.append(vocabulary[token])
    return {
        "text": text,
        "tokens": tokens,
        "token_count": len(tokens),
        "vocabulary": vocabulary,
        "token_ids": ids,
        "note": "Educational regex tokenizer. It is not the BPE tokenizer used by GPT models.",
    }


def stable_softmax(values, temperature: float = 1.0):
    values = np.asarray(values, dtype=float)
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")
    scaled = values / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)


def causal_mask(sequence_length: int) -> list:
    if not 1 <= sequence_length <= 64:
        raise ValueError("Sequence length must be between 1 and 64.")
    return np.tril(np.ones((sequence_length, sequence_length), dtype=int)).tolist()


def sinusoidal_positions(sequence_length: int, dimension: int) -> list:
    if not 1 <= sequence_length <= 64 or not 2 <= dimension <= 128:
        raise ValueError("Use sequence length 1-64 and dimension 2-128.")
    positions = np.arange(sequence_length)[:, None]
    dims = np.arange(dimension)[None, :]
    rates = np.power(10000.0, -(2 * (dims // 2)) / dimension)
    angles = positions * rates
    result = np.where(dims % 2 == 0, np.sin(angles), np.cos(angles))
    return np.round(result, 6).tolist()


def build_attention_demo(tokens: list[str], causal: bool = True) -> dict:
    """Compute QK^T/sqrt(d), softmax weights, and weighted values."""
    if not tokens:
        raise ValueError("Enter at least one token.")
    if len(tokens) > 24:
        raise ValueError("Use 24 tokens or fewer for this visualization.")
    dimension = 8
    rng = np.random.default_rng(seed=42)
    x = rng.normal(0.0, 1.0, size=(len(tokens), dimension))
    # Fixed projection matrices make the demo reproducible and inspectable.
    q = x @ rng.normal(0, 0.35, size=(dimension, dimension))
    k = x @ rng.normal(0, 0.35, size=(dimension, dimension))
    v = x @ rng.normal(0, 0.35, size=(dimension, dimension))
    scores = (q @ k.T) / np.sqrt(dimension)
    if causal:
        scores[np.triu(np.ones(scores.shape, dtype=bool), k=1)] = -1e9
    weights = stable_softmax(scores, 1.0)
    output = weights @ v
    return {
        "tokens": tokens,
        "dimension": dimension,
        "queries": np.round(q, 4).tolist(),
        "keys": np.round(k, 4).tolist(),
        "values": np.round(v, 4).tolist(),
        "scores": np.round(scores, 4).tolist(),
        "attention_matrix": np.round(weights, 4).tolist(),
        "output": np.round(output, 4).tolist(),
        "output_shape": list(output.shape),
        "causal": causal,
        "explanation": "Q, K and V are generated from seeded random demonstration weights. The matrix calculation is real, but these are not learned model parameters.",
    }


def math_calculation(operation: str, values: list, second: list | None = None) -> dict:
    a = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError("Inputs must contain finite numbers.")
    if operation == "softmax":
        if a.ndim != 1 or a.size == 0:
            raise ValueError("Softmax expects a non-empty one-dimensional list.")
        result = stable_softmax(a)
        formula = "softmax(x_i) = exp(x_i) / sum(exp(x_j))"
    elif operation == "dot":
        if second is None:
            raise ValueError("A second vector is required.")
        b = np.asarray(second, dtype=float)
        if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
            raise ValueError("Dot product requires two vectors of equal length.")
        result = np.dot(a, b)
        formula = "a · b = sum(a_i * b_i)"
    elif operation == "cosine":
        if second is None:
            raise ValueError("A second vector is required.")
        b = np.asarray(second, dtype=float)
        if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
            raise ValueError("Cosine similarity requires two vectors of equal length.")
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            raise ValueError("Cosine similarity is undefined for a zero vector.")
        result = float(np.dot(a, b) / denom)
        formula = "cos(a,b) = (a · b) / (||a|| ||b||)"
    elif operation == "transpose":
        if a.ndim != 2:
            raise ValueError("Transpose expects a matrix.")
        result = a.T
        formula = "A^T swaps rows and columns"
    elif operation == "matmul":
        if second is None:
            raise ValueError("A second matrix is required.")
        b = np.asarray(second, dtype=float)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("Matrix dimensions do not align for multiplication.")
        result = a @ b
        formula = "C[i,j] = sum(A[i,k] * B[k,j])"
    else:
        raise ValueError("Unsupported operation.")
    if isinstance(result, np.ndarray):
        result = np.round(result, 8).tolist()
    elif isinstance(result, np.generic):
        result = float(result)
    return {
        "operation": operation,
        "formula": formula,
        "input_shape": list(a.shape),
        "result": result,
    }



def fit_linear_regression(x_values: list, y_values: list) -> dict:
    """Fit y = slope*x + intercept with least squares; educational, one feature."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2 or x.size > 100:
        raise ValueError("Provide matching one-dimensional x and y arrays with 2-100 points.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("All training values must be finite numbers.")
    if np.ptp(x) == 0:
        raise ValueError("The x values must contain at least two different values.")
    design = np.column_stack((x, np.ones_like(x)))
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = slope * x + intercept
    residual = y - predicted
    mse = float(np.mean(residual ** 2))
    mae = float(np.mean(np.abs(residual)))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(residual ** 2)) / total if total else (1.0 if mse == 0 else 0.0)
    return {
        "slope": round(float(slope), 8), "intercept": round(float(intercept), 8),
        "predictions": np.round(predicted, 8).tolist(),
        "metrics": {"mae": round(mae, 8), "mse": round(mse, 8), "r2": round(r2, 8)},
        "formula": "y_hat = slope * x + intercept",
        "explanation": "The least-squares solution chooses the line that minimizes the sum of squared residuals. This is a one-feature linear regression demonstration, not a trained neural network."
    }
}
