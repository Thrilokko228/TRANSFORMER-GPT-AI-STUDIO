"""Small DDPM-style forward noising process for educational visualization."""
import numpy as np


def diffuse_forward(samples, timesteps: int = 12, beta_start: float = 0.0001,
                    beta_end: float = 0.02, seed: int = 42) -> dict:
    x0 = np.asarray(samples, dtype=np.float64)
    if x0.ndim != 1 or not 4 <= x0.size <= 32:
        raise ValueError("Provide a one-dimensional sample vector containing 4-32 values.")
    if not np.all(np.isfinite(x0)):
        raise ValueError("All sample values must be finite numbers.")
    if not isinstance(timesteps, (int, np.integer)) or not 2 <= timesteps <= 50:
        raise ValueError("Timesteps must be an integer between 2 and 50.")
    if not np.isfinite(beta_start) or not np.isfinite(beta_end) or not 0 < beta_start < beta_end < 1:
        raise ValueError("Require 0 < beta_start < beta_end < 1.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 1_000_000:
        raise ValueError("Seed must be an integer between 0 and 1000000.")

    betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    rng = np.random.default_rng(seed)
    trajectory = []
    for index, (beta, alpha, alpha_bar) in enumerate(zip(betas, alphas, alpha_bars), start=1):
        noise = rng.normal(0.0, 1.0, size=x0.shape)
        noisy = np.sqrt(alpha_bar) * x0 + np.sqrt(1.0 - alpha_bar) * noise
        trajectory.append({
            "timestep": index,
            "beta": round(float(beta), 8),
            "alpha": round(float(alpha), 8),
            "alpha_bar": round(float(alpha_bar), 8),
            "signal_scale": round(float(np.sqrt(alpha_bar)), 8),
            "noise_scale": round(float(np.sqrt(1.0 - alpha_bar)), 8),
            "values": np.round(noisy, 6).tolist(),
        })
    return {
        "original": np.round(x0, 6).tolist(),
        "timesteps": timesteps,
        "beta_start": float(beta_start),
        "beta_end": float(beta_end),
        "trajectory": trajectory,
        "note": "This visualizes only the forward noising distribution q(x_t | x_0). It does not train a denoiser or perform learned reverse generation.",
    }


def train_toy_diffusion(steps: int = 3000, timesteps: int = 12,
                        batch_size: int = 64, learning_rate: float = 0.01,
                        seed: int = 42) -> dict:
    """Train a tiny noise-prediction MLP and sample a one-dimensional toy DDPM."""
    if not isinstance(steps, (int, np.integer)) or not 500 <= steps <= 10000:
        raise ValueError("Training steps must be an integer between 500 and 10000.")
    if not isinstance(timesteps, (int, np.integer)) or not 4 <= timesteps <= 30:
        raise ValueError("Diffusion timesteps must be an integer between 4 and 30.")
    if not isinstance(batch_size, (int, np.integer)) or not 16 <= batch_size <= 256:
        raise ValueError("Batch size must be an integer between 16 and 256.")
    if not np.isfinite(learning_rate) or not 0.0001 <= learning_rate <= 0.05:
        raise ValueError("Learning rate must be between 0.0001 and 0.05.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 1_000_000:
        raise ValueError("Seed must be an integer between 0 and 1000000.")

    rng = np.random.default_rng(seed)
    betas = np.linspace(0.0001, 0.02, timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)
    hidden_size = 16
    params = {
        "w1": rng.normal(0.0, 0.35, (2, hidden_size)),
        "b1": np.zeros((1, hidden_size)),
        "w2": rng.normal(0.0, 0.25, (hidden_size, 1)),
        "b2": np.zeros((1, 1)),
    }
    first_moment = {key: np.zeros_like(value) for key, value in params.items()}
    second_moment = {key: np.zeros_like(value) for key, value in params.items()}

    def predict_noise(features):
        hidden = np.tanh(features @ params["w1"] + params["b1"])
        prediction = hidden @ params["w2"] + params["b2"]
        return prediction, hidden

    history = []
    for step in range(1, steps + 1):
        clean = rng.normal(1.5, 0.5, size=(batch_size, 1))
        indices = rng.integers(0, timesteps, size=(batch_size,))
        noise = rng.normal(0.0, 1.0, size=(batch_size, 1))
        signal_scale = np.sqrt(alpha_bars[indices]).reshape(-1, 1)
        noise_scale = np.sqrt(1.0 - alpha_bars[indices]).reshape(-1, 1)
        noisy = signal_scale * clean + noise_scale * noise
        time_feature = (indices / max(1, timesteps - 1)).reshape(-1, 1)
        features = np.concatenate((noisy, time_feature), axis=1)

        predicted, hidden = predict_noise(features)
        error = predicted - noise
        loss = float(np.mean(error * error))
        d_prediction = (2.0 / batch_size) * error
        gradients = {
            "w2": hidden.T @ d_prediction,
            "b2": np.sum(d_prediction, axis=0, keepdims=True),
        }
        d_hidden = d_prediction @ params["w2"].T
        d_pre_activation = d_hidden * (1.0 - hidden * hidden)
        gradients["w1"] = features.T @ d_pre_activation
        gradients["b1"] = np.sum(d_pre_activation, axis=0, keepdims=True)

        for key in params:
            first_moment[key] = 0.9 * first_moment[key] + 0.1 * gradients[key]
            second_moment[key] = 0.999 * second_moment[key] + 0.001 * (gradients[key] ** 2)
            m_hat = first_moment[key] / (1.0 - 0.9 ** step)
            v_hat = second_moment[key] / (1.0 - 0.999 ** step)
            params[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

        if step == 1 or step % max(1, steps // 20) == 0 or step == steps:
            history.append({"step": step, "noise_prediction_mse": round(loss, 6)})

    generated = rng.normal(0.0, 1.0, size=(256, 1))
    for index in range(timesteps - 1, -1, -1):
        time_feature = np.full((len(generated), 1), index / max(1, timesteps - 1))
        features = np.concatenate((generated, time_feature), axis=1)
        predicted_noise, _ = predict_noise(features)
        mean = (generated - (betas[index] / np.sqrt(1.0 - alpha_bars[index])) * predicted_noise) / np.sqrt(alphas[index])
        if index > 0:
            generated = mean + np.sqrt(betas[index]) * rng.normal(0.0, 1.0, size=generated.shape)
        else:
            generated = mean

    values = generated.reshape(-1)
    return {
        "training_steps": steps,
        "timesteps": timesteps,
        "batch_size": batch_size,
        "final_noise_prediction_mse": history[-1]["noise_prediction_mse"],
        "loss_history": history,
        "generated_samples": np.round(values[:32], 5).tolist(),
        "generated_distribution": {
            "mean": round(float(np.mean(values)), 5),
            "std": round(float(np.std(values)), 5),
            "count": int(values.size),
        },
        "target_distribution": {"mean": 1.5, "std": 0.5},
        "note": "A tiny MLP learned to predict Gaussian noise on synthetic one-dimensional data, then performed DDPM-style reverse sampling. This demonstrates the denoising objective; it is not an image diffusion model.",
    }
