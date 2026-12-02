"""A tiny GRU trained from scratch with backpropagation through time."""
import numpy as np


def train_tiny_gru(sequences, labels, epochs: int = 3000,
                   learning_rate: float = 0.08, hidden_size: int = 8,
                   seed: int = 42) -> dict:
    x = np.asarray(sequences, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 1 or not 4 <= x.shape[0] <= 128 or not 2 <= x.shape[1] <= 12:
        raise ValueError("Provide 4-128 sequences, each 2-12 steps long with one feature per step.")
    if y.shape != (len(x),) or not np.all(np.isin(y, [0.0, 1.0])) or set(y.tolist()) != {0.0, 1.0}:
        raise ValueError("Provide one binary target (0 or 1) for every sequence, with both classes present.")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Sequence values must be finite numbers between 0 and 1.")
    if not 100 <= epochs <= 5000 or not 0.001 <= learning_rate <= 0.5 or not 2 <= hidden_size <= 32:
        raise ValueError("Use 100-5000 epochs, learning rate 0.001-0.5 and hidden size 2-32.")

    count, steps, _ = x.shape
    rng = np.random.default_rng(seed)
    gates = {
        name: {"wx": rng.normal(0.0, 0.25, (1, hidden_size)),
               "wh": rng.normal(0.0, 0.18, (hidden_size, hidden_size)),
               "b": np.zeros((1, hidden_size))}
        for name in ("z", "r", "n")
    }
    output_weights = rng.normal(0.0, 0.3, (hidden_size, 1))
    output_bias = np.zeros((1, 1))

    def sigmoid(value):
        return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))

    def forward():
        hidden = np.zeros((count, hidden_size))
        cache = []
        for step in range(steps):
            previous = hidden
            z = sigmoid(x[:, step, :] @ gates["z"]["wx"] + previous @ gates["z"]["wh"] + gates["z"]["b"])
            r = sigmoid(x[:, step, :] @ gates["r"]["wx"] + previous @ gates["r"]["wh"] + gates["r"]["b"])
            candidate = np.tanh(x[:, step, :] @ gates["n"]["wx"] + (r * previous) @ gates["n"]["wh"] + gates["n"]["b"])
            hidden = (1.0 - z) * candidate + z * previous
            cache.append((previous, z, r, candidate))
        probabilities = sigmoid(np.clip(hidden @ output_weights + output_bias, -30.0, 30.0))
        return probabilities, cache

    def loss_value(probabilities):
        clipped = np.clip(probabilities.reshape(-1), 1e-10, 1.0 - 1e-10)
        return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))

    initial_probabilities, _ = forward()
    initial_loss = loss_value(initial_probabilities)
    history = []
    for epoch in range(1, epochs + 1):
        probabilities, cache = forward()
        d_logits = (probabilities - y.reshape(-1, 1)) / count
        final_hidden = (1.0 - cache[-1][1]) * cache[-1][3] + cache[-1][1] * cache[-1][0]
        d_output_weights = final_hidden.T @ d_logits
        d_output_bias = np.sum(d_logits, axis=0, keepdims=True)
        d_hidden = d_logits @ output_weights.T
        gradients = {name: {"wx": np.zeros_like(gates[name]["wx"]),
                            "wh": np.zeros_like(gates[name]["wh"]),
                            "b": np.zeros_like(gates[name]["b"])}
                     for name in gates}

        for step in range(steps - 1, -1, -1):
            previous, z, r, candidate = cache[step]
            d_candidate = d_hidden * (1.0 - z)
            d_z = d_hidden * (previous - candidate)
            d_previous = d_hidden * z
            d_candidate_pre = d_candidate * (1.0 - candidate * candidate)
            reset_previous = r * previous
            gradients["n"]["wx"] += x[:, step, :].T @ d_candidate_pre
            gradients["n"]["wh"] += reset_previous.T @ d_candidate_pre
            gradients["n"]["b"] += np.sum(d_candidate_pre, axis=0, keepdims=True)
            d_reset_previous = d_candidate_pre @ gates["n"]["wh"].T
            d_r = d_reset_previous * previous
            d_previous += d_reset_previous * r
            d_r_pre = d_r * r * (1.0 - r)
            d_z_pre = d_z * z * (1.0 - z)

            gradients["r"]["wx"] += x[:, step, :].T @ d_r_pre
            gradients["r"]["wh"] += previous.T @ d_r_pre
            gradients["r"]["b"] += np.sum(d_r_pre, axis=0, keepdims=True)
            gradients["z"]["wx"] += x[:, step, :].T @ d_z_pre
            gradients["z"]["wh"] += previous.T @ d_z_pre
            gradients["z"]["b"] += np.sum(d_z_pre, axis=0, keepdims=True)
            d_hidden = d_previous + d_r_pre @ gates["r"]["wh"].T + d_z_pre @ gates["z"]["wh"].T

        grad_parts = [part for gate in gradients.values() for part in gate.values()] + [d_output_weights, d_output_bias]
        norm = float(np.sqrt(sum(np.sum(part * part) for part in grad_parts)))
        scale = min(1.0, 5.0 / max(norm, 1e-12))
        for name in gradients:
            for key in gradients[name]:
                gates[name][key] -= learning_rate * gradients[name][key] * scale
        output_weights -= learning_rate * d_output_weights * scale
        output_bias -= learning_rate * d_output_bias * scale

        if epoch == 1 or epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            history.append({"epoch": epoch, "loss": round(loss_value(probabilities), 6)})

    final_probabilities, final_cache = forward()
    predictions = (final_probabilities.reshape(-1) >= 0.5).astype(int)
    _, z, r, _ = final_cache[-1]
    return {
        "architecture": "Input → update/reset gates + candidate state → blended hidden state → sigmoid classifier",
        "epochs": epochs,
        "hidden_size": hidden_size,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(loss_value(final_probabilities), 6),
        "accuracy": round(float(np.mean(predictions == y)), 6),
        "predictions": predictions.tolist(),
        "labels": y.astype(int).tolist(),
        "probabilities": np.round(final_probabilities.reshape(-1), 6).tolist(),
        "loss_history": history,
        "gate_means": {"update": round(float(np.mean(z)), 6), "reset": round(float(np.mean(r)), 6)},
        "learned_parameters": int(sum(p.size for gate in gates.values() for p in gate.values()) + output_weights.size + output_bias.size),
        "note": "A small GRU trained from scratch with backpropagation through time on a synthetic binary sequence task. It is an educational model, not a pretrained sequence model.",
    }
