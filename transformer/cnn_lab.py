"""A tiny NumPy convolutional classifier for 4x4 teaching examples."""
import numpy as np


def train_tiny_cnn(images, labels, epochs: int = 1200,
                   learning_rate: float = 0.08, seed: int = 42) -> dict:
    x = np.asarray(images, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 3 or x.shape[1:] != (4, 4) or not 4 <= x.shape[0] <= 128:
        raise ValueError("Provide 4-128 images, each with exactly 4 rows and 4 columns.")
    if y.ndim != 1 or len(y) != len(x) or not np.all(np.isin(y, [0, 1])):
        raise ValueError("Provide one binary class label (0 or 1) for every image.")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Training data must contain examples from both classes.")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Image pixels must be finite values between 0 and 1.")
    if not 100 <= epochs <= 3000 or not 0.001 <= learning_rate <= 0.5:
        raise ValueError("Use 100-3000 epochs and a learning rate from 0.001 to 0.5.")

    count = len(y)
    filters_count = 4
    rng = np.random.default_rng(seed)
    filters = rng.normal(0.0, 0.2, (filters_count, 2, 2))
    conv_bias = np.zeros(filters_count)
    dense_weights = rng.normal(0.0, 0.2, (3 * 3 * filters_count, 2))
    dense_bias = np.zeros(2)

    patches = np.empty((count, 3, 3, 2, 2), dtype=np.float64)
    for row in range(3):
        for column in range(3):
            patches[:, row, column] = x[:, row:row + 2, column:column + 2]

    def forward():
        convolution = np.einsum("nhwij,fij->nhwf", patches, filters) + conv_bias
        activated = np.maximum(convolution, 0.0)
        flattened = activated.reshape(count, -1)
        logits = flattened @ dense_weights + dense_bias
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / np.maximum(exponentials.sum(axis=1, keepdims=True), 1e-12)
        return probabilities, convolution, flattened

    def cross_entropy(probabilities):
        return float(-np.log(np.maximum(probabilities[np.arange(count), y], 1e-12)).mean())

    initial_probabilities, _, _ = forward()
    initial_loss = cross_entropy(initial_probabilities)
    history = []
    for step in range(1, epochs + 1):
        probabilities, convolution, flattened = forward()
        d_logits = probabilities.copy()
        d_logits[np.arange(count), y] -= 1.0
        d_logits /= count

        d_dense_weights = flattened.T @ d_logits
        d_dense_bias = d_logits.sum(axis=0)
        d_flattened = d_logits @ dense_weights.T
        d_activated = d_flattened.reshape(convolution.shape)
        d_convolution = d_activated * (convolution > 0.0)
        d_filters = np.einsum("nhwf,nhwij->fij", d_convolution, patches)
        d_conv_bias = d_convolution.sum(axis=(0, 1, 2))

        dense_weights -= learning_rate * d_dense_weights
        dense_bias -= learning_rate * d_dense_bias
        filters -= learning_rate * d_filters
        conv_bias -= learning_rate * d_conv_bias

        if step == 1 or step % max(1, epochs // 20) == 0 or step == epochs:
            history.append({"epoch": step, "loss": round(cross_entropy(probabilities), 6)})

    final_probabilities, _, _ = forward()
    predictions = final_probabilities.argmax(axis=1)
    return {
        "architecture": "4x4 input → 4 learned 2x2 convolution filters → ReLU → flatten → 2-class softmax",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "sample_count": count,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(cross_entropy(final_probabilities), 6),
        "accuracy": round(float(np.mean(predictions == y)), 6),
        "predictions": predictions.tolist(),
        "labels": y.tolist(),
        "class_probabilities": np.round(final_probabilities, 6).tolist(),
        "filters": np.round(filters, 5).tolist(),
        "loss_history": history,
        "learned_parameters": int(filters.size + conv_bias.size + dense_weights.size + dense_bias.size),
        "note": "A tiny CNN trained from scratch on your supplied 4x4 examples. It demonstrates convolution and backpropagation; it is not a pretrained image model.",
    }
