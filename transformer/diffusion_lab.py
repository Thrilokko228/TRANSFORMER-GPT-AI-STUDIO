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
