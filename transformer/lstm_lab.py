"""A tiny LSTM trained from scratch with backpropagation through time."""
import numpy as np


def train_tiny_lstm(sequences, labels, epochs: int = 3000,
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
    gates = {}
    for name in ("i", "f", "o", "g"):
        gates[name] = {
            "wx": rng.normal(0.0, 0.25, (1, hidden_size)),
            "wh": rng.normal(0.0, 0.18, (hidden_size, hidden_size)),
            "b": np.ones((1, hidden_size)) if name == "f" else np.zeros((1, hidden_size)),
        }
    output_weights = rng.normal(0.0, 0.3, (hidden_size, 1))
    output_bias = np.zeros((1, 1))

    def sigmoid(value):
        return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))

    def forward():
        hidden = np.zeros((count, hidden_size))
        cell = np.zeros((count, hidden_size))
        cache = []
        for step in range(steps):
            previous_hidden, previous_cell = hidden, cell
            values = {}
            for name in ("i", "f", "o"):
                p = gates[name]
                values[name] = sigmoid(x[:, step, :] @ p["wx"] + previous_hidden @ p["wh"] + p["b"])
            p = gates["g"]
            values["g"] = np.tanh(x[:, step, :] @ p["wx"] + previous_hidden @ p["wh"] + p["b"])
            cell = values["f"] * previous_cell + values["i"] * values["g"]
            cell_tanh = np.tanh(cell)
            hidden = values["o"] * cell_tanh
            cache.append((previous_hidden, previous_cell, values, cell, cell_tanh))
        logits = np.clip(hidden @ output_weights + output_bias, -30.0, 30.0)
        probabilities = sigmoid(logits)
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
        d_output_weights = cache[-1][0] * 0.0
        # The output uses the final hidden state from the last cached step.
        final_hidden = cache[-1][4] * cache[-1][2]["o"]
        d_output_weights = final_hidden.T @ d_logits
        d_output_bias = np.sum(d_logits, axis=0, keepdims=True)
        d_hidden = d_logits @ output_weights.T
        gradients = {name: {"wx": np.zeros_like(gates[name]["wx"]),
                            "wh": np.zeros_like(gates[name]["wh"]),
                            "b": np.zeros_like(gates[name]["b"])}
                     for name in ("i", "f", "o", "g")}
        d_cell = np.zeros((count, hidden_size))

        for step in range(steps - 1, -1, -1):
            previous_hidden, previous_cell, values, cell, cell_tanh = cache[step]
            d_o = d_hidden * cell_tanh
            d_c = d_cell + d_hidden * values["o"] * (1.0 - cell_tanh * cell_tanh)
            d_f = d_c * previous_cell
            d_cell_previous = d_c * values["f"]
            d_i = d_c * values["g"]
            d_g = d_c * values["i"]
            derivatives = {
                "i": d_i * values["i"] * (1.0 - values["i"]),
                "f": d_f * values["f"] * (1.0 - values["f"]),
                "o": d_o * values["o"] * (1.0 - values["o"]),
                "g": d_g * (1.0 - values["g"] * values["g"]),
            }
            d_hidden_previous = np.zeros_like(d_hidden)
            for name, derivative in derivatives.items():
                gradients[name]["wx"] += x[:, step, :].T @ derivative
                gradients[name]["wh"] += previous_hidden.T @ derivative
                gradients[name]["b"] += np.sum(derivative, axis=0, keepdims=True)
                d_hidden_previous += derivative @ gates[name]["wh"].T
            d_hidden = d_hidden_previous
            d_cell = d_cell_previous

        # Global-norm clipping keeps small teaching runs numerically stable.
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
    last_gates = final_cache[-1][2]
    return {
        "architecture": "Input → input/forget/output gates + cell candidate → memory cell → hidden state → sigmoid classifier",
        "epochs": epochs,
        "hidden_size": hidden_size,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(loss_value(final_probabilities), 6),
        "accuracy": round(float(np.mean(predictions == y)), 6),
        "predictions": predictions.tolist(),
        "labels": y.astype(int).tolist(),
        "probabilities": np.round(final_probabilities.reshape(-1), 6).tolist(),
        "loss_history": history,
        "gate_means": {name: round(float(np.mean(value)), 6) for name, value in last_gates.items()},
        "learned_parameters": int(sum(p.size for gate in gates.values() for p in gate.values()) + output_weights.size + output_bias.size),
        "note": "A small LSTM trained from scratch with backpropagation through time on a synthetic binary sequence task. It is an educational model, not a pretrained sequence model.",
    }
