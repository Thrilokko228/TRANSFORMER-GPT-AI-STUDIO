"""Small, deterministic numerical demonstrations for Transformer education.

These are educational calculations, not trained GPT weights or model inference.
"""
import re
import ast
from collections import Counter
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


def train_xor_network(epochs: int = 3000, learning_rate: float = 0.8) -> dict:
    """Train a tiny 2-4-1 sigmoid MLP on XOR using NumPy backpropagation."""
    if not isinstance(epochs, (int, np.integer)) or not 100 <= epochs <= 10000:
        raise ValueError("Epochs must be an integer between 100 and 10000.")
    if not np.isfinite(learning_rate) or not 0.01 <= learning_rate <= 5.0:
        raise ValueError("Learning rate must be between 0.01 and 5.0.")
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = np.array([[0.], [1.], [1.], [0.]])
    rng = np.random.default_rng(seed=7)
    w1 = rng.normal(0, 0.8, size=(2, 4))
    b1 = np.zeros((1, 4))
    w2 = rng.normal(0, 0.8, size=(4, 1))
    b2 = np.zeros((1, 1))
    sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    history = []
    initial_loss = None
    interval = max(1, epochs // 40)
    for epoch in range(1, epochs + 1):
        hidden = sigmoid(x @ w1 + b1)
        output = sigmoid(hidden @ w2 + b2)
        loss = float(np.mean((output - y) ** 2))
        if initial_loss is None:
            initial_loss = loss
        if epoch == 1 or epoch % interval == 0 or epoch == epochs:
            history.append({"epoch": epoch, "loss": round(loss, 8)})
        d_output = (2.0 / len(x)) * (output - y) * output * (1.0 - output)
        grad_w2 = hidden.T @ d_output
        grad_b2 = np.sum(d_output, axis=0, keepdims=True)
        d_hidden = (d_output @ w2.T) * hidden * (1.0 - hidden)
        grad_w1 = x.T @ d_hidden
        grad_b1 = np.sum(d_hidden, axis=0, keepdims=True)
        w2 -= learning_rate * grad_w2
        b2 -= learning_rate * grad_b2
        w1 -= learning_rate * grad_w1
        b1 -= learning_rate * grad_b1
    hidden = sigmoid(x @ w1 + b1)
    output = sigmoid(hidden @ w2 + b2)
    final_loss = float(np.mean((output - y) ** 2))
    predictions = output.ravel()
    labels = (predictions >= 0.5).astype(int)
    return {
        "architecture": "2 inputs → 4 sigmoid hidden neurons → 1 sigmoid output",
        "epochs": epochs, "learning_rate": float(learning_rate),
        "initial_loss": round(float(initial_loss), 8), "final_loss": round(final_loss, 8),
        "accuracy": round(float(np.mean(labels == y.ravel())), 4),
        "loss_history": history,
        "samples": [{"inputs": row.astype(int).tolist(), "target": int(target[0]), "probability": round(float(prob), 6), "prediction": int(label)} for row, target, prob, label in zip(x, y, predictions, labels)],
        "hidden_activations": np.round(hidden, 4).tolist(),
        "note": "A small neural network trained from scratch on the four XOR examples using sigmoid activations, mean-squared error and backpropagation. It is a teaching demo, not a general-purpose pretrained model."
    }


def build_ppmi_embeddings(text: str, window_size: int = 2, dimension: int = 8, focus_word: str | None = None) -> dict:
    """Build small count-based word vectors using PPMI and truncated SVD."""
    if not isinstance(text, str) or len(text) > 5000:
        raise ValueError("Provide a corpus containing at most 5000 characters.")
    if not 1 <= window_size <= 4 or not 2 <= dimension <= 16:
        raise ValueError("Window size must be 1-4 and embedding dimension 2-16.")
    tokens = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text.lower())
    if len(tokens) < 4:
        raise ValueError("Enter at least four words to build a useful co-occurrence matrix.")
    words = list(dict.fromkeys(tokens))
    if len(words) < 2 or len(words) > 40:
        raise ValueError("The corpus must contain between 2 and 40 unique words.")
    index = {word: i for i, word in enumerate(words)}
    counts = np.zeros((len(words), len(words)), dtype=float)
    for position, token in enumerate(tokens):
        for offset in range(1, window_size + 1):
            weight = 1.0 / offset
            left, right = position - offset, position + offset
            if left >= 0 and tokens[left] != token:
                counts[index[token], index[tokens[left]]] += weight
            if right < len(tokens) and tokens[right] != token:
                counts[index[token], index[tokens[right]]] += weight
    total = float(np.sum(counts))
    if total <= 0:
        raise ValueError("The corpus did not produce context pairs. Add more varied words.")
    row_sum = np.sum(counts, axis=1, keepdims=True)
    col_sum = np.sum(counts, axis=0, keepdims=True)
    expected = (row_sum @ col_sum) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.divide(counts * total, expected, out=np.zeros_like(counts), where=expected > 0)
        ppmi = np.maximum(np.log(ratio, where=ratio > 0, out=np.zeros_like(ratio)), 0.0)
    u, singular, _ = np.linalg.svd(ppmi, full_matrices=False)
    size = min(dimension, len(singular))
    vectors = np.zeros((len(words), dimension), dtype=float)
    if size:
        vectors[:, :size] = u[:, :size] * np.sqrt(singular[:size])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    similarities = normalized @ normalized.T
    focus = (focus_word or words[0]).strip().lower()
    if focus not in index:
        raise ValueError("Focus word is not present in the corpus vocabulary.")
    focus_index = index[focus]
    nearest = sorted(((word, float(similarities[focus_index, i])) for i, word in enumerate(words) if i != focus_index), key=lambda item: item[1], reverse=True)[:5]
    return {
        "words": words, "focus_word": focus,
        "embeddings": np.round(vectors, 4).tolist(),
        "similarity_matrix": np.round(similarities, 4).tolist(),
        "cooccurrence_matrix": np.round(counts, 3).tolist(),
        "nearest_neighbors": [{"word": word, "similarity": round(score, 4)} for word, score in nearest],
        "window_size": window_size, "dimension": dimension,
        "method": "Positive Pointwise Mutual Information (PPMI) + truncated Singular Value Decomposition (SVD)",
        "note": "These are corpus-trained count-based distributional vectors. This lab is not Word2Vec, GloVe, FastText or a pretrained embedding model."
    }


def generate_bigram_text(corpus: str, prompt: str, max_tokens: int = 20, temperature: float = 1.0, top_k: int = 5, top_p: float = 0.9, seed: int = 42) -> dict:
    """Train a tiny word-level bigram model and sample tokens with top-k/top-p."""
    if not isinstance(corpus, str) or len(corpus) > 5000:
        raise ValueError("Training corpus must contain at most 5000 characters.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a prompt using words from the training corpus.")
    if not 1 <= max_tokens <= 50 or not 1 <= top_k <= 20:
        raise ValueError("Generate 1-50 tokens and use top-k between 1 and 20.")
    if not np.isfinite(temperature) or not 0.1 <= temperature <= 2.5:
        raise ValueError("Temperature must be between 0.1 and 2.5.")
    if not np.isfinite(top_p) or not 0.1 <= top_p <= 1.0:
        raise ValueError("Top-p must be between 0.1 and 1.0.")
    tokenize = lambda value: re.findall(r"\w+|[^\w\s]", value.lower(), flags=re.UNICODE)
    training_tokens = tokenize(corpus)
    prompt_tokens = tokenize(prompt)
    if len(training_tokens) < 8:
        raise ValueError("Training corpus must contain at least eight tokens.")
    if not prompt_tokens:
        raise ValueError("Prompt must contain at least one recognizable token.")
    vocabulary = list(dict.fromkeys(training_tokens))
    if len(vocabulary) < 3 or len(vocabulary) > 100:
        raise ValueError("Corpus must contain between 3 and 100 unique tokens.")
    index = {token: i for i, token in enumerate(vocabulary)}
    if prompt_tokens[-1] not in index:
        raise ValueError("The final prompt token must appear in the training corpus.")
    transitions = np.zeros((len(vocabulary), len(vocabulary)), dtype=float)
    for left, right in zip(training_tokens, training_tokens[1:]):
        transitions[index[left], index[right]] += 1.0
    unigram = np.bincount([index[token] for token in training_tokens], minlength=len(vocabulary)).astype(float)
    rng = np.random.default_rng(seed)
    generated = list(prompt_tokens)
    steps = []
    current = prompt_tokens[-1]
    for step in range(1, max_tokens + 1):
        counts = transitions[index[current]].copy()
        if not np.any(counts):
            counts = unigram.copy()
        probabilities = (counts + 0.05) / (np.sum(counts) + 0.05 * len(counts))
        logits = np.log(np.maximum(probabilities, 1e-12)) / temperature
        scaled = stable_softmax(logits)
        order = np.argsort(scaled)[::-1]
        keep = order[:min(top_k, len(order))]
        filtered = np.zeros_like(scaled)
        filtered[keep] = scaled[keep]
        filtered /= np.sum(filtered)
        sorted_indices = np.argsort(filtered)[::-1]
        cumulative = np.cumsum(filtered[sorted_indices])
        cutoff = int(np.searchsorted(cumulative, top_p, side="left")) + 1
        nucleus = sorted_indices[:max(1, cutoff)]
        nucleus_probs = np.zeros_like(filtered)
        nucleus_probs[nucleus] = filtered[nucleus]
        nucleus_probs /= np.sum(nucleus_probs)
        chosen_index = int(rng.choice(len(vocabulary), p=nucleus_probs))
        chosen = vocabulary[chosen_index]
        candidates = [{ "token": vocabulary[i], "probability": round(float(nucleus_probs[i]), 5) } for i in np.argsort(nucleus_probs)[::-1][:5] if nucleus_probs[i] > 0]
        steps.append({ "step": step, "context": current, "chosen": chosen, "candidates": candidates })
        generated.append(chosen)
        current = chosen
    generated_text = " ".join(generated)
    for punctuation in [".", ",", "!", "?", ";", ":", ")"]:
        generated_text = generated_text.replace(" " + punctuation, punctuation)
    generated_text = generated_text.replace("( ", "(")
    return {
        "generated_text": generated_text,
        "generated_tokens": generated,
        "steps": steps,
        "vocabulary_size": len(vocabulary),
        "training_token_count": len(training_tokens),
        "settings": { "max_tokens": max_tokens, "temperature": temperature, "top_k": top_k, "top_p": top_p, "seed": seed },
        "note": "This is a tiny word-level bigram model trained from the supplied corpus. It demonstrates autoregressive sampling and decoding controls; it is not an LLM or pretrained GPT model."
    }


def retrieve_rag_context(documents: str, query: str, chunk_size: int = 40, top_k: int = 3) -> dict:
    """Retrieve relevant text chunks with a small transparent TF-IDF cosine ranker."""
    if not isinstance(documents, str) or len(documents) > 12000:
        raise ValueError("Provide documents containing at most 12000 characters.")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a question or search query.")
    if not 10 <= chunk_size <= 120 or not 1 <= top_k <= 5:
        raise ValueError("Chunk size must be 10-120 words and top-k must be 1-5.")
    tokenize = lambda value: re.findall(r"[a-zA-Z0-9]+", value.lower())
    paragraphs = [part.strip() for part in documents.splitlines() if part.strip()]
    chunks = []
    stride = max(1, chunk_size - chunk_size // 4)
    for source_index, paragraph in enumerate(paragraphs, start=1):
        words = paragraph.split()
        for start in range(0, len(words), stride):
            part = " ".join(words[start:start + chunk_size])
            terms = tokenize(part)
            if terms:
                chunks.append({"id": f"S{source_index}-C{len(chunks) + 1}", "source": source_index, "text": part, "terms": terms})
            if start + chunk_size >= len(words):
                break
    if not chunks:
        raise ValueError("Add at least one non-empty document paragraph.")
    query_terms = tokenize(query)
    if not query_terms:
        raise ValueError("Question must contain searchable words or numbers.")
    document_frequency = {}
    for chunk in chunks:
        for term in set(chunk["terms"]):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    vocab = set(document_frequency) | set(query_terms)
    idf = {term: np.log((len(chunks) + 1) / (document_frequency.get(term, 0) + 1)) + 1.0 for term in vocab}
    def vectorize(terms):
        counts = {}
        for term in terms:
            counts[term] = counts.get(term, 0) + 1
        return {term: count / max(1, len(terms)) * idf[term] for term, count in counts.items()}
    qvec = vectorize(query_terms)
    qnorm = np.sqrt(sum(value * value for value in qvec.values()))
    ranked = []
    for chunk in chunks:
        dvec = vectorize(chunk["terms"])
        dnorm = np.sqrt(sum(value * value for value in dvec.values()))
        dot = sum(value * dvec.get(term, 0.0) for term, value in qvec.items())
        score = dot / (qnorm * dnorm) if qnorm and dnorm else 0.0
        ranked.append({key: chunk[key] for key in ("id", "source", "text")} | {"score": round(float(score), 5)})
    ranked.sort(key=lambda item: item["score"], reverse=True)
    selected = ranked[:top_k]
    context = "\n\n".join(f"[{item['id']}] {item['text']}" for item in selected if item["score"] > 0)
    return {
        "query": query, "chunk_count": len(chunks),
        "results": selected, "context": context,
        "method": "Term Frequency–Inverse Document Frequency (TF-IDF) with cosine similarity",
        "note": "This lab demonstrates the retrieval stage of RAG. It ranks supplied text chunks; it does not call an LLM or generate an answer."
    }


def _safe_numeric_expression(expression: str) -> float:
    """Evaluate only numeric literals and a small allowlist of arithmetic AST nodes."""
    if not isinstance(expression, str) or len(expression) > 120:
        raise ValueError("Enter a short arithmetic expression (maximum 120 characters).")
    try:
        root = ast.parse(expression, mode="eval").body
    except SyntaxError as exc:
        raise ValueError("Expression syntax is invalid.") from exc
    def visit(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): value = left + right
            elif isinstance(node.op, ast.Sub): value = left - right
            elif isinstance(node.op, ast.Mult): value = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0: raise ValueError("Division by zero is not allowed.")
                value = left / right
            elif isinstance(node.op, ast.Mod):
                if right == 0: raise ValueError("Modulo by zero is not allowed.")
                value = left % right
            else:
                if abs(right) > 8: raise ValueError("Exponent magnitude must not exceed 8.")
                if abs(left) > 1e12: raise ValueError("Power base is outside the supported numeric range.")
                try:
                    value = left ** right
                except OverflowError as exc:
                    raise ValueError("Power result is outside the supported numeric range.") from exc
        else:
            raise ValueError("Only numbers, parentheses and +, -, *, /, %, ** operators are allowed.")
        if not np.isfinite(value) or abs(value) > 1e12:
            raise ValueError("Calculation result is outside the supported numeric range.")
        return float(value)
    return visit(root)


def run_safe_agent(task: str, tool_choice: str = "auto", expression: str = "", text: str = "", documents: str = "", query: str = "") -> dict:
    """Run one auditable, allowlisted tool call; never executes arbitrary code or shell commands."""
    if not isinstance(task, str) or not task.strip() or len(task) > 500:
        raise ValueError("Describe a task using 1-500 characters.")
    allowed = {"auto", "calculator", "text_inspector", "knowledge_retriever"}
    if tool_choice not in allowed:
        raise ValueError("Choose an available tool.")
    tool = tool_choice
    if tool == "auto":
        if expression.strip():
            tool = "calculator"
        elif documents.strip() and query.strip():
            tool = "knowledge_retriever"
        else:
            tool = "text_inspector"
    steps = [
        {"stage": "Observe", "detail": task.strip()},
        {"stage": "Plan", "detail": f"Select the allowlisted {tool.replace('_', ' ')} tool for this task."},
    ]
    if tool == "calculator":
        result = {"expression": expression, "value": round(_safe_numeric_expression(expression), 8)}
        summary = f"The calculation result is {result['value']}."
    elif tool == "text_inspector":
        source = text if text.strip() else task
        words = re.findall(r"[A-Za-z0-9']+", source.lower())
        counts = Counter(words)
        result = {
            "characters": len(source), "word_count": len(words),
            "unique_words": len(counts),
            "top_terms": [{"term": term, "count": count} for term, count in counts.most_common(5)],
        }
        summary = f"Inspected {result['word_count']} words and found {result['unique_words']} unique terms."
    else:
        if not documents.strip() or not query.strip():
            raise ValueError("Knowledge retrieval needs both documents and a query.")
        result = retrieve_rag_context(documents, query, 40, 3)
        summary = f"Retrieved {sum(1 for item in result['results'] if item['score'] > 0)} relevant passages for the query."
    steps.append({"stage": "Act", "detail": f"Call {tool.replace('_', ' ')} with validated inputs."})
    steps.append({"stage": "Observe", "detail": summary})
    verified = bool(result) and (tool != "calculator" or np.isfinite(result["value"]))
    steps.append({"stage": "Verify", "detail": "Tool output passed basic validation." if verified else "Tool output could not be verified."})
    return {
        "task": task, "selected_tool": tool, "steps": steps,
        "tool_result": result, "final_response": summary,
        "verified": verified,
        "safety_note": "Only the named built-in tools ran. No arbitrary Python, shell, filesystem or network access was granted."
    }


def kmeans_clustering(points, k: int = 3, max_iterations: int = 50, seed: int = 42) -> dict:
    """Run deterministic k-means with k-means++ initialization and Lloyd updates."""
    data = np.asarray(points, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2 or not 4 <= data.shape[0] <= 100:
        raise ValueError("Provide 4-100 two-dimensional data points.")
    if not np.all(np.isfinite(data)):
        raise ValueError("All point coordinates must be finite numbers.")
    if not 2 <= k <= 6 or k > len(data):
        raise ValueError("Choose k between 2 and 6, no greater than the point count.")
    if not 1 <= max_iterations <= 100:
        raise ValueError("Iterations must be between 1 and 100.")
    if len(np.unique(data, axis=0)) < k:
        raise ValueError("Provide at least k distinct points.")
    rng = np.random.default_rng(seed)
    centers = [data[int(rng.integers(len(data)))].copy()]
    while len(centers) < k:
        distances = np.min(np.stack([np.sum((data - center) ** 2, axis=1) for center in centers]), axis=0)
        total = float(np.sum(distances))
        if total <= 0:
            remaining = [row for row in data if not any(np.array_equal(row, center) for center in centers)]
            centers.append(remaining[0].copy())
        else:
            centers.append(data[int(rng.choice(len(data), p=distances / total))].copy())
    centers = np.asarray(centers, dtype=float)
    history = []
    labels = np.zeros(len(data), dtype=int)
    for iteration in range(1, max_iterations + 1):
        distances = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        updated = centers.copy()
        for cluster in range(k):
            members = data[labels == cluster]
            if len(members):
                updated[cluster] = np.mean(members, axis=0)
            else:
                nearest_distance = np.min(distances, axis=1)
                updated[cluster] = data[int(np.argmax(nearest_distance))]
        inertia = float(np.sum((data - updated[labels]) ** 2))
        history.append({"iteration": iteration, "inertia": round(inertia, 6)})
        converged = np.allclose(updated, centers, atol=1e-8)
        centers = updated
        if converged:
            break
    distances = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distances, axis=1)
    inertia = float(np.sum((data - centers[labels]) ** 2))
    return {
        "points": np.round(data, 4).tolist(),
        "labels": labels.astype(int).tolist(),
        "centroids": np.round(centers, 4).tolist(),
        "inertia_history": history,
        "inertia": round(inertia, 6),
        "iterations": len(history),
        "k": k,
        "note": "K-means alternates between assigning each point to its nearest centroid and recomputing cluster means. Cluster IDs are arbitrary labels."
    }


def fit_logistic_regression(features, labels, epochs: int = 3000, learning_rate: float = 0.3) -> dict:
    """Fit a two-feature binary logistic regression classifier with NumPy gradient descent."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not 4 <= x.shape[0] <= 100:
        raise ValueError("Provide 4-100 data points with exactly two features each.")
    if y.ndim != 1 or y.size != x.shape[0] or not np.all(np.isin(y, [0, 1])):
        raise ValueError("Provide one binary label (0 or 1) for every point.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("All features and labels must be finite numbers.")
    if len(np.unique(y)) != 2:
        raise ValueError("Training data must contain both classes, 0 and 1.")
    if not isinstance(epochs, (int, np.integer)) or not 100 <= epochs <= 10000:
        raise ValueError("Epochs must be between 100 and 10000.")
    if not np.isfinite(learning_rate) or not 0.01 <= learning_rate <= 2.0:
        raise ValueError("Learning rate must be between 0.01 and 2.0.")
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    normalized = (x - mean) / scale
    weights = np.zeros(2, dtype=float)
    bias = 0.0
    sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    history = []
    interval = max(1, epochs // 40)
    for epoch in range(1, epochs + 1):
        probabilities = sigmoid(normalized @ weights + bias)
        clipped = np.clip(probabilities, 1e-9, 1 - 1e-9)
        loss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))
        if epoch == 1 or epoch % interval == 0 or epoch == epochs:
            history.append({"epoch": epoch, "loss": round(loss, 8)})
        error = probabilities - y
        weights -= learning_rate * (normalized.T @ error) / len(y)
        bias -= learning_rate * float(np.mean(error))
    probabilities = sigmoid(normalized @ weights + bias)
    predictions = (probabilities >= 0.5).astype(int)
    final_loss = float(-np.mean(y * np.log(np.clip(probabilities, 1e-9, 1 - 1e-9)) + (1 - y) * np.log(np.clip(1 - probabilities, 1e-9, 1 - 1e-9))))
    return {
        "features": np.round(x, 4).tolist(), "labels": y.astype(int).tolist(),
        "probabilities": np.round(probabilities, 6).tolist(),
        "predictions": predictions.tolist(),
        "accuracy": round(float(np.mean(predictions == y)), 4),
        "final_loss": round(final_loss, 8), "loss_history": history,
        "weights": np.round(weights, 6).tolist(), "bias": round(float(bias), 6),
        "feature_mean": np.round(mean, 6).tolist(), "feature_scale": np.round(scale, 6).tolist(),
        "epochs": epochs, "learning_rate": float(learning_rate),
        "note": "A two-feature binary logistic regression model trained with batch gradient descent and binary cross-entropy. It is a classical ML classifier, not a neural network."
    }
