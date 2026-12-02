"""Train a tiny decoder-only Transformer language model with NumPy backpropagation.

The model is intentionally small and trains only on the submitted character corpus.
It is a genuine learned one-block causal-attention model, not a pretrained GPT.
"""
import numpy as np


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.maximum(exp_values.sum(axis=axis, keepdims=True), 1e-12)


def _forward(params: dict, input_ids: np.ndarray):
    embedding = params["embedding"]
    x = embedding[input_ids] + params["position"][:len(input_ids)]
    q = x @ params["wq"]
    k = x @ params["wk"]
    v = x @ params["wv"]
    scores = (q @ k.T) / np.sqrt(x.shape[-1])
    mask = np.triu(np.ones(scores.shape, dtype=bool), k=1)
    scores = np.where(mask, -1e9, scores)
    attention = _softmax(scores, axis=1)
    context = attention @ v
    hidden_input = x + context
    hidden = np.tanh(hidden_input @ params["w1"] + params["b1"])
    feed_forward = hidden @ params["w2"] + params["b2"]
    output = hidden_input + feed_forward
    logits = output @ embedding.T
    probabilities = _softmax(logits, axis=1)
    return probabilities, {
        "x": x, "q": q, "k": k, "v": v, "attention": attention,
        "hidden_input": hidden_input, "hidden": hidden, "output": output,
        "mask": mask,
    }


def _loss_and_gradients(params: dict, input_ids: np.ndarray, targets: np.ndarray):
    probabilities, cache = _forward(params, input_ids)
    length = len(targets)
    loss = float(-np.log(np.maximum(probabilities[np.arange(length), targets], 1e-12)).mean())
    d_logits = probabilities.copy()
    d_logits[np.arange(length), targets] -= 1.0
    d_logits /= length

    gradients = {key: np.zeros_like(value) for key, value in params.items()}
    gradients["embedding"] += d_logits.T @ cache["output"]
    d_output = d_logits @ params["embedding"]

    gradients["w2"] = cache["hidden"].T @ d_output
    gradients["b2"] = d_output.sum(axis=0)
    d_hidden = d_output @ params["w2"].T
    d_hidden_input_ff = d_hidden * (1.0 - cache["hidden"] ** 2)
    gradients["w1"] = cache["hidden_input"].T @ d_hidden_input_ff
    gradients["b1"] = d_hidden_input_ff.sum(axis=0)

    d_hidden_input = d_output + d_hidden_input_ff @ params["w1"].T
    d_context = d_hidden_input
    d_attention = d_context @ cache["v"].T
    d_v = cache["attention"].T @ d_context
    d_scores = cache["attention"] * (
        d_attention - np.sum(d_attention * cache["attention"], axis=1, keepdims=True)
    )
    d_scores[cache["mask"]] = 0.0
    scale = np.sqrt(cache["x"].shape[-1])
    d_q = (d_scores @ cache["k"]) / scale
    d_k = (d_scores.T @ cache["q"]) / scale
    gradients["wq"] = cache["x"].T @ d_q
    gradients["wk"] = cache["x"].T @ d_k
    gradients["wv"] = cache["x"].T @ d_v
    d_x = (
        d_hidden_input
        + d_q @ params["wq"].T
        + d_k @ params["wk"].T
        + d_v @ params["wv"].T
    )
    np.add.at(gradients["embedding"], input_ids, d_x)
    gradients["position"][:len(input_ids)] = d_x
    return loss, gradients


def _initialise(vocab_size: int, context_length: int, dimension: int, hidden_size: int, rng):
    scale = 1.0 / np.sqrt(dimension)
    return {
        "embedding": rng.normal(0, scale, (vocab_size, dimension)),
        "position": rng.normal(0, scale, (context_length, dimension)),
        "wq": rng.normal(0, scale, (dimension, dimension)),
        "wk": rng.normal(0, scale, (dimension, dimension)),
        "wv": rng.normal(0, scale, (dimension, dimension)),
        "w1": rng.normal(0, scale, (dimension, hidden_size)),
        "b1": np.zeros(hidden_size),
        "w2": rng.normal(0, 1.0 / np.sqrt(hidden_size), (hidden_size, dimension)),
        "b2": np.zeros(dimension),
    }


def _adam_update(params, gradients, first, second, step, learning_rate):
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    norm = np.sqrt(sum(float(np.sum(gradient * gradient)) for gradient in gradients.values()))
    clip = min(1.0, 1.0 / max(norm, 1e-12))
    for key in params:
        gradient = gradients[key] * clip
        first[key] = beta1 * first[key] + (1 - beta1) * gradient
        second[key] = beta2 * second[key] + (1 - beta2) * (gradient * gradient)
        m_hat = first[key] / (1 - beta1 ** step)
        v_hat = second[key] / (1 - beta2 ** step)
        params[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)


def train_tiny_gpt(text: str, prompt: str, training_steps: int = 200,
                   context_length: int = 16, dimension: int = 16,
                   hidden_size: int = 32, max_new_tokens: int = 40,
                   temperature: float = 0.8, top_k: int = 5, seed: int = 42) -> dict:
    if not isinstance(text, str) or len(text) < 30 or len(text) > 4000:
        raise ValueError("Training text must contain 30-4000 characters.")
    if not isinstance(prompt, str) or not prompt or len(prompt) > 80:
        raise ValueError("Enter a prompt containing 1-80 characters.")
    if not 20 <= training_steps <= 500:
        raise ValueError("Training steps must be between 20 and 500.")
    if not 4 <= context_length <= 32:
        raise ValueError("Context length must be between 4 and 32.")
    if not 4 <= dimension <= 24 or not 8 <= hidden_size <= 64:
        raise ValueError("Model dimensions are outside the supported educational range.")
    if not 1 <= max_new_tokens <= 100 or not 0.1 <= temperature <= 2.0 or not 1 <= top_k <= 20:
        raise ValueError("Generation settings are outside the supported range.")

    vocabulary = sorted(set(text))
    if len(vocabulary) > 80:
        raise ValueError("The training corpus contains more than 80 unique characters. Use a smaller alphabet.")
    char_to_id = {char: index for index, char in enumerate(vocabulary)}
    missing = sorted(set(prompt) - set(char_to_id))
    if missing:
        raise ValueError("Prompt contains characters not present in the training corpus: " + " ".join(missing))
    ids = np.asarray([char_to_id[char] for char in text], dtype=np.int64)
    prompt_ids = [char_to_id[char] for char in prompt]
    context_length = min(context_length, len(ids) - 1)
    rng = np.random.default_rng(seed)
    params = _initialise(len(vocabulary), context_length, dimension, hidden_size, rng)
    first = {key: np.zeros_like(value) for key, value in params.items()}
    second = {key: np.zeros_like(value) for key, value in params.items()}

    fixed_x = ids[:context_length]
    fixed_y = ids[1:context_length + 1]
    initial_probabilities, _ = _forward(params, fixed_x)
    initial_loss = float(-np.log(np.maximum(initial_probabilities[np.arange(context_length), fixed_y], 1e-12)).mean())
    loss_history = []
    for step in range(1, training_steps + 1):
        start = int(rng.integers(0, len(ids) - context_length))
        input_ids = ids[start:start + context_length]
        targets = ids[start + 1:start + context_length + 1]
        loss, gradients = _loss_and_gradients(params, input_ids, targets)
        _adam_update(params, gradients, first, second, step, learning_rate=0.025)
        if step == 1 or step % max(1, training_steps // 20) == 0 or step == training_steps:
            loss_history.append({"step": step, "loss": round(loss, 6)})

    final_probabilities, _ = _forward(params, fixed_x)
    final_loss = float(-np.log(np.maximum(final_probabilities[np.arange(context_length), fixed_y], 1e-12)).mean())

    generated_ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        input_window = np.asarray(generated_ids[-context_length:], dtype=np.int64)
        probabilities, _ = _forward(params, input_window)
        next_probabilities = probabilities[-1].copy()
        next_probabilities = _softmax(np.log(np.maximum(next_probabilities, 1e-12)) / temperature)
        candidate_count = min(top_k, len(next_probabilities))
        candidate_ids = np.argsort(next_probabilities)[-candidate_count:]
        candidate_probs = next_probabilities[candidate_ids]
        candidate_probs /= candidate_probs.sum()
        next_id = int(rng.choice(candidate_ids, p=candidate_probs))
        generated_ids.append(next_id)

    generated_text = "".join(vocabulary[index] for index in generated_ids)
    return {
        "generated_text": generated_text,
        "prompt": prompt,
        "training_steps": training_steps,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "loss_history": loss_history,
        "vocabulary": vocabulary,
        "vocabulary_size": len(vocabulary),
        "context_length": context_length,
        "embedding_dimension": dimension,
        "feed_forward_dimension": hidden_size,
        "architecture": "One-block decoder-only Transformer: learned token/position embeddings, one causal self-attention head, residual connection, tanh feed-forward network and tied output embeddings.",
        "learned_parameters": int(sum(value.size for value in params.values())),
        "round_trip_prompt_preserved": generated_text.startswith(prompt),
        "note": "This is a genuinely trained, tiny character-level Transformer language model built from scratch on the supplied corpus. It is not a pretrained GPT, uses a small dataset and model, and may generate low-quality text. Training is performed per request; weights are not persisted.",
    }
