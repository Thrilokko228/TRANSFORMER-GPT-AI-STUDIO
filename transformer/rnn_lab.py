"""A tiny vanilla RNN trained with backpropagation through time."""
import numpy as np


def train_tiny_rnn(sequences, labels, epochs: int = 4000,
                   learning_rate: float = 0.1, hidden_size: int = 8,
                   seed: int = 42) -> dict:
    x = np.asarray(sequences, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 1 or not 4 <= x.shape[0] <= 128 or not 2 <= x.shape[1] <= 12:
        raise ValueError("Provide 4-128 sequences, each 2-12 steps long with one feature per step.")
    if y.shape != (len(x),) or not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("Provide one binary target (0 or 1) for every sequence.")
    if set(y.tolist()) != {0.0, 1.0}:
        raise ValueError("Training data must contain both target classes.")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Sequence values must be finite numbers between 0 and 1.")
    if not 100 <= epochs <= 5000 or not 0.001 <= learning_rate <= 0.5 or not 2 <= hidden_size <= 32:
        raise ValueError("Use 100-5000 epochs, learning rate 0.001-0.5 and hidden size 2-32.")

    count, steps, _ = x.shape
    rng = np.random.default_rng(seed)
    input_weights = rng.normal(0.0, 0.3, (1, hidden_size))
    recurrent_weights = rng.normal(0.0, 0.3, (hidden_size, hidden_size))
    recurrent_bias = np.zeros((1, hidden_size))
    output_weights = rng.normal(0.0, 0.3, (hidden_size, 1))
    output_bias = np.zeros((1, 1))

    def forward():
        hidden = np.zeros((count, hidden_size))
        cache = []
        for step in range(steps):
            previous = hidden
            hidden = np.tanh(x[:, step, :] @ input_weights + previous @ recurrent_weights + recurrent_bias)
            cache.append((hidden, previous))
        logits = hidden @ output_weights + output_bias
        logits = np.clip(logits, -40.0, 40.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        return probabilities, cache

    def loss_value(probabilities):
        clipped = np.clip(probabilities.reshape(-1), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))

    initial_probabilities, _ = forward()
    initial_loss = loss_value(initial_probabilities)
    history = []
    for epoch in range(1, epochs + 1):
        probabilities, cache = forward()
        d_logits = (probabilities - y.reshape(-1, 1)) / count
        d_output_weights = cache[-1][0].T @ d_logits
        d_output_bias = d_logits.sum(axis=0, keepdims=True)
        d_hidden = d_logits @ output_weights.T
        d_input_weights = np.zeros_like(input_weights)
        d_recurrent_weights = np.zeros_like(recurrent_weights)
        d_recurrent_bias = np.zeros_like(recurrent_bias)

        for step in range(steps - 1, -1, -1):
            hidden, previous = cache[step]
            d_activation = d_hidden * (1.0 - hidden * hidden)
            d_input_weights += x[:, step, :].T @ d_activation
            d_recurrent_weights += previous.T @ d_activation
            d_recurrent_bias += d_activation.sum(axis=0, keepdims=True)
            d_hidden = d_activation @ recurrent_weights.T

        input_weights -= learning_rate * d_input_weights
        recurrent_weights -= learning_rate * d_recurrent_weights
        recurrent_bias -= learning_rate * d_recurrent_bias
        output_weights -= learning_rate * d_output_weights
        output_bias -= learning_rate * d_output_bias

        if epoch == 1 or epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            history.append({"epoch": epoch, "loss": round(loss_value(probabilities), 6)})

    final_probabilities, _ = forward()
    predictions = (final_probabilities.reshape(-1) >= 0.5).astype(int)
    return {
        "architecture": "Input sequence → shared tanh recurrent cell → final hidden state → sigmoid classifier",
        "epochs": epochs,
        "hidden_size": hidden_size,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(loss_value(final_probabilities), 6),
        "accuracy": round(float(np.mean(predictions == y)), 6),
        "predictions": predictions.tolist(),
        "labels": y.astype(int).tolist(),
        "probabilities": np.round(final_probabilities.reshape(-1), 6).tolist(),
        "loss_history": history,
        "learned_parameters": int(input_weights.size + recurrent_weights.size + recurrent_bias.size + output_weights.size + output_bias.size),
        "note": "A vanilla RNN trained from scratch with backpropagation through time on your supplied binary sequences. It is a small teaching model, not an LSTM, GRU or pretrained sequence model.",
    }
