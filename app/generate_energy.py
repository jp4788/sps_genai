
import torch
from torchvision.utils import save_image

from app.energy_model import EnergyModel


def generate():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the trained Energy Model
    model = EnergyModel().to(device)

    model.load_state_dict(
        torch.load(
            "app/energy_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    model.eval()

    # Start with 10 random images
    images = torch.randn(10, 3, 32, 32, device=device)

    # Langevin sampling
    for _ in range(100):
        images = images.detach().requires_grad_(True)

        energy = model(images).sum()
        gradient = torch.autograd.grad(
            energy, images
        )[0]

        with torch.no_grad():
            images = images - 0.1 * gradient
            images = images + (
                (2 * 0.1) ** 0.5
                * torch.randn_like(images)
            )
            images.clamp_(-1, 1)

    # Save generated images
    images = (images.detach() + 1) / 2

    save_image(
        images,
        "app/energy_samples.png",
        nrow=5
    )

    print("Energy model images saved!")


if __name__ == "__main__":
    generate()
