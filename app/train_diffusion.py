
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from app.diffusion_model import DiffusionModel


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load CIFAR-10 dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Create diffusion model
    model = DiffusionModel(timesteps=100).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, _ in loader:
            images = images.to(device)
            batch_size = images.size(0)

            # Select random timesteps
            t = torch.randint(
                0, model.timesteps,
                (batch_size,),
                device=device
            )

            # Add noise to images
            noise = torch.randn_like(images)

            alpha_bar = model.alpha_bars[t].view(-1, 1, 1, 1)

            noisy_images = (
                torch.sqrt(alpha_bar) * images
                + torch.sqrt(1 - alpha_bar) * noise
            )

            # Predict noise
            predicted_noise = model(noisy_images, t)

            # Calculate loss
            loss = criterion(predicted_noise, noise)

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
    torch.save(model.state_dict(), "app/diffusion_model.pth")
    print("Diffusion model saved!")


if __name__ == "__main__":
    train()
