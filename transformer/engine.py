import re
import numpy as np


def tokenize_text(text: str) -> dict:
    """A deliberately simple educational tokenizer, not GPT's BPE tokenizer."""
    tokens = re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)
    vocabulary = {}
    token_ids = []
    for token in tokens:
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
        token_ids.append(vocabulary[token])
    return {
        "text": text,
        "tokens": tokens,
        "token_count": len(tokens),
        "vocabulary": vocabulary,
        "token_ids": token_ids,
        "note": "This demo uses a simple regex tokenizer, not the BPE tokenizer used by GPT models.",
    }


def build_attention_demo(tokens: list[str]) -> dict:
    """Build a reproducible, illustrative scaled dot-product attention matrix."""
    if not tokens:
        return {"tokens": [], "attention_matrix": [], "explanation": "No tokens to display."}

    dimension = 8
    rng = np.random.default_rng(seed=42)
    embeddings = rng.normal(0.0, 1.0, size=(len(tokens), dimension))
    queries = embeddings
    keys = embeddings
    values = embeddings

    scores = (queries @ keys.T) / np.sqrt(dimension)

    # Causal mask: a token cannot attend to future token positions.
    future_mask = np.triu(np.ones(scores.shape, dtype=bool), k=1)
    scores[future_mask] = -1e9

    scores -= np.max(scores, axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= np.sum(weights, axis=1, keepdims=True)
    output = weights @ values

    return {
        "tokens": tokens,
        "attention_matrix": np.round(weights, 4).tolist(),
        "output_shape": list(output.shape),
        "explanation": (
            "Each row represents one token's attention distribution. "
            "The causal mask prevents a position from attending to future tokens. "
            "Vectors are randomly initialized for demonstration, not learned."
        ),
    }
