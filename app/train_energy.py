
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from app.energy_model import EnergyModel


def langevin_sampling(model, images, steps=20, step_size=0.1):
    # Start from random images
    samples = torch.randn_like(images)

    # Update the images to reduce their energy
    for _ in range(steps):
        samples = samples.detach().requires_grad_(True)

        energy = model(samples).sum()
        gradient = torch.autograd.grad(
            energy, samples
        )[0]

        with torch.no_grad():
            samples = samples - step_size * gradient
            samples = samples + (
                (2 * step_size) ** 0.5
                * torch.randn_like(samples)
            )
            samples.clamp_(-1, 1)

    return samples.detach()


def train():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load CIFAR-10
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    model = EnergyModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    epochs = 10

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for real_images, _ in loader:
            real_images = real_images.to(device)

            # Generate negative samples
            fake_images = langevin_sampling(
                model, real_images
            )

            # Energy for real and generated images
            real_energy = model(real_images).mean()
            fake_energy = model(fake_images).mean()

            # Contrastive loss
            loss = real_energy - fake_energy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {total_loss / len(loader):.4f}",
            flush=True
        )

    # Save trained model
    torch.save(
        model.state_dict(),
        "app/energy_model.pth"
    )
    print("Energy model saved!")


if __name__ == "__main__":
    train()
