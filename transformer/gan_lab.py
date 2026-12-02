"""A deliberately small one-dimensional adversarial GAN teaching experiment."""
import numpy as np


def train_toy_gan(steps: int = 2000, batch_size: int = 64,
                  learning_rate: float = 0.005, seed: int = 42) -> dict:
    if not isinstance(steps, (int, np.integer)) or not 100 <= steps <= 5000:
        raise ValueError("Training steps must be an integer between 100 and 5000.")
    if not isinstance(batch_size, (int, np.integer)) or not 8 <= batch_size <= 256:
        raise ValueError("Batch size must be an integer between 8 and 256.")
    if not np.isfinite(learning_rate) or not 0.0001 <= learning_rate <= 0.05:
        raise ValueError("Learning rate must be between 0.0001 and 0.05.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 1_000_000:
        raise ValueError("Seed must be an integer between 0 and 1000000.")

    rng = np.random.default_rng(seed)
    real_mean, real_std = 1.5, 0.5
    generator_scale, generator_bias = 0.8, 0.0
    discriminator_linear, discriminator_quadratic, discriminator_bias = 0.0, 0.0, 0.0
    history = []

    def sigmoid(value):
        return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))

    def bce(probabilities, targets):
        p = np.clip(probabilities, 1e-9, 1.0 - 1e-9)
        return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))

    for step in range(1, steps + 1):
        real = rng.normal(real_mean, real_std, size=(batch_size, 1))
        noise = rng.normal(0.0, 1.0, size=(batch_size, 1))
        fake = generator_scale * noise + generator_bias

        real_prob = sigmoid(discriminator_linear * real + discriminator_quadratic * real * real + discriminator_bias)
        fake_prob = sigmoid(discriminator_linear * fake + discriminator_quadratic * fake * fake + discriminator_bias)
        d_real = (real_prob - 1.0) / batch_size
        d_fake = fake_prob / batch_size
        grad_d_linear = float(np.mean(d_real * real + d_fake * fake))
        grad_d_quadratic = float(np.mean(d_real * real * real + d_fake * fake * fake))
        grad_d_bias = float(np.mean(d_real + d_fake))
        discriminator_linear -= learning_rate * float(np.clip(grad_d_linear, -2.0, 2.0))
        discriminator_quadratic -= learning_rate * float(np.clip(grad_d_quadratic, -2.0, 2.0))
        discriminator_bias -= learning_rate * float(np.clip(grad_d_bias, -2.0, 2.0))

        fake = generator_scale * noise + generator_bias
        fake_prob = sigmoid(discriminator_linear * fake + discriminator_quadratic * fake * fake + discriminator_bias)
        gradient_fake = (fake_prob - 1.0) * (discriminator_linear + 2.0 * discriminator_quadratic * fake)
        grad_g_scale = float(np.mean(gradient_fake * noise))
        grad_g_bias = float(np.mean(gradient_fake))
        generator_scale -= learning_rate * 0.5 * float(np.clip(grad_g_scale, -2.0, 2.0))
        generator_bias -= learning_rate * 0.5 * float(np.clip(grad_g_bias, -2.0, 2.0))
        generator_scale = float(np.clip(generator_scale, -5.0, 5.0))
        generator_bias = float(np.clip(generator_bias, -5.0, 5.0))

        if step == 1 or step % max(1, steps // 20) == 0 or step == steps:
            real_loss = bce(real_prob, np.ones_like(real_prob))
            fake_loss = bce(fake_prob, np.zeros_like(fake_prob))
            generator_loss = bce(fake_prob, np.ones_like(fake_prob))
            history.append({
                "step": step,
                "discriminator_loss": round((real_loss + fake_loss) / 2.0, 6),
                "generator_loss": round(generator_loss, 6),
            })

    generated = generator_scale * rng.normal(0.0, 1.0, size=1024) + generator_bias
    return {
        "steps": steps,
        "batch_size": batch_size,
        "real_distribution": {"mean": real_mean, "std": real_std},
        "generated_distribution": {
            "mean": round(float(np.mean(generated)), 6),
            "std": round(float(np.std(generated)), 6),
            "scale": round(generator_scale, 6),
            "bias": round(generator_bias, 6),
        },
        "discriminator": {
            "linear_weight": round(discriminator_linear, 6),
            "quadratic_weight": round(discriminator_quadratic, 6),
            "bias": round(discriminator_bias, 6),
        },
        "loss_history": history,
        "history": history,
        "note": "A toy 1D GAN with an affine generator and a quadratic-logit discriminator trained adversarially on a synthetic Gaussian distribution. It demonstrates the generator/discriminator game; it is not an image GAN or a general-purpose generator.",
    }
