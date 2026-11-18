
import torch
from torchvision.utils import save_image

from app.diffusion_model import DiffusionModel


def generate():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = DiffusionModel(timesteps=100).to(device)

    model.load_state_dict(
        torch.load(
            "app/diffusion_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    model.eval()

    # Start with random noise
    x = torch.randn(10, 3, 32, 32, device=device)

    # Reverse diffusion
    with torch.no_grad():
        for t in reversed(range(model.timesteps)):
            timesteps = torch.full(
                (10,), t, device=device, dtype=torch.long
            )

            predicted_noise = model(x, timesteps)

            alpha = model.alphas[t]
            alpha_bar = model.alpha_bars[t]
            beta = model.betas[t]

            x = (
                x - (beta / torch.sqrt(1 - alpha_bar))
                * predicted_noise
            ) / torch.sqrt(alpha)

            if t > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)

    # Convert images from [-1, 1] to [0, 1]
    images = (x.clamp(-1, 1) + 1) / 2

    save_image(images, "app/diffusion_samples.png", nrow=5)
    print("Generated images saved to app/diffusion_samples.png")


if __name__ == "__main__":
    generate()
