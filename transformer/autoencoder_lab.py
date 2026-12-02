"""A tiny NumPy undercomplete autoencoder trained with reconstruction loss."""
import numpy as np


def train_tiny_autoencoder(samples, epochs: int = 5000,
                           learning_rate: float = 1.0, latent_size: int = 2,
                           seed: int = 42) -> dict:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 4 or not 4 <= x.shape[0] <= 128:
        raise ValueError("Provide 4-128 samples with exactly four numeric features each.")
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x > 1):
        raise ValueError("Autoencoder input features must be finite values between 0 and 1.")
    if not 100 <= epochs <= 5000 or not 0.001 <= learning_rate <= 2.0 or not 1 <= latent_size <= 3:
        raise ValueError("Use 100-5000 epochs, learning rate 0.001-2.0 and latent size 1-3.")

    count = len(x)
    rng = np.random.default_rng(seed)
    encoder_weights = rng.normal(0.0, 0.5, (4, latent_size))
    encoder_bias = np.zeros((1, latent_size))
    decoder_weights = rng.normal(0.0, 0.5, (latent_size, 4))
    decoder_bias = np.zeros((1, 4))

    def sigmoid(values):
        return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))

    def forward():
        latent = sigmoid(x @ encoder_weights + encoder_bias)
        reconstruction = sigmoid(latent @ decoder_weights + decoder_bias)
        return latent, reconstruction

    def mse(reconstruction):
        return float(np.mean((reconstruction - x) ** 2))

    _, initial_reconstruction = forward()
    initial_loss = mse(initial_reconstruction)
    history = []
    for epoch in range(1, epochs + 1):
        latent, reconstruction = forward()
        d_reconstruction = (2.0 / x.size) * (reconstruction - x)
        d_decoder_activation = d_reconstruction * reconstruction * (1.0 - reconstruction)
        d_decoder_weights = latent.T @ d_decoder_activation
        d_decoder_bias = d_decoder_activation.sum(axis=0, keepdims=True)
        d_latent = d_decoder_activation @ decoder_weights.T
        d_encoder_activation = d_latent * latent * (1.0 - latent)
        d_encoder_weights = x.T @ d_encoder_activation
        d_encoder_bias = d_encoder_activation.sum(axis=0, keepdims=True)

        encoder_weights -= learning_rate * d_encoder_weights
        encoder_bias -= learning_rate * d_encoder_bias
        decoder_weights -= learning_rate * d_decoder_weights
        decoder_bias -= learning_rate * d_decoder_bias

        if epoch == 1 or epoch % max(1, epochs // 20) == 0 or epoch == epochs:
            history.append({"epoch": epoch, "mse": round(mse(reconstruction), 6)})

    latent, reconstruction = forward()
    return {
        "architecture": f"4-feature input → {latent_size}-unit sigmoid bottleneck → 4-feature sigmoid reconstruction",
        "epochs": epochs,
        "latent_size": latent_size,
        "initial_mse": round(initial_loss, 6),
        "final_mse": round(mse(reconstruction), 6),
        "latent_vectors": np.round(latent, 5).tolist(),
        "reconstructions": np.round(reconstruction, 5).tolist(),
        "original_samples": x.tolist(),
        "loss_history": history,
        "learned_parameters": int(encoder_weights.size + encoder_bias.size + decoder_weights.size + decoder_bias.size),
        "note": "A tiny undercomplete autoencoder trained from scratch on supplied four-feature data using mean squared reconstruction error. It is a teaching example, not a pretrained representation model.",
    }
