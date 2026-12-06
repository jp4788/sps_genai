from app.gan_model import Generator
from fastapi.responses import Response
from torchvision.utils import save_image

from fastapi import FastAPI, UploadFile, File, HTTPException
from app.embedding_model import calculate_embedding
from app.cnn_model import CNN

import torch
from torchvision import transforms
from PIL import Image
from io import BytesIO
from pathlib import Path

app = FastAPI()


@app.get("/")
def read_root():
    return {"message": "Word Embedding API is running"}


@app.get("/embedding/{word}")
def get_embedding(word: str):
    embedding = calculate_embedding(word)

    return {
        "word": word,
        "embedding": embedding.tolist()
    }


# Load the trained CNN model
model = CNN()

model_path = Path(__file__).with_name("cnn_model.pth")
model.load_state_dict(
    torch.load(model_path, map_location="cpu", weights_only=True)
)
model.eval()

classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        image = Image.open(BytesIO(image_data)).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image_tensor)
            predicted_class = torch.argmax(outputs, dim=1).item()

        return {"class": classes[predicted_class]}

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

# Load the trained GAN generator
gan_generator = Generator()

gan_model_path = Path(__file__).with_name("gan_generator.pth")
gan_generator.load_state_dict(
    torch.load(gan_model_path, map_location="cpu", weights_only=True)
)
gan_generator.eval()


@app.get("/generate")
def generate_image():
    noise = torch.randn(1, 100)

    with torch.no_grad():
        generated_image = gan_generator(noise)

    buffer = BytesIO()
    save_image(
        generated_image,
        buffer,
        format="PNG",
        normalize=True,
        value_range=(-1, 1)
    )

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )



# Diffusion Model API
from app.diffusion_model import DiffusionModel

diffusion_model = DiffusionModel(timesteps=100)
diffusion_model.load_state_dict(
    torch.load(
        Path(__file__).with_name("diffusion_model.pth"),
        map_location="cpu",
        weights_only=True
    )
)
diffusion_model.eval()


@app.get("/generate_diffusion")
def generate_diffusion_image():
    x = torch.randn(1, 3, 32, 32)

    with torch.no_grad():
        for t in reversed(range(diffusion_model.timesteps)):
            timestep = torch.full((1,), t, dtype=torch.long)

            predicted_noise = diffusion_model(x, timestep)

            alpha = diffusion_model.alphas[t]
            alpha_bar = diffusion_model.alpha_bars[t]
            beta = diffusion_model.betas[t]

            x = (
                x - beta / torch.sqrt(1 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha)

            if t > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)

    buffer = BytesIO()
    save_image(
        (x.clamp(-1, 1) + 1) / 2,
        buffer,
        format="PNG"
    )

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )


# Energy-Based Model API
from app.energy_model import EnergyModel

energy_model = EnergyModel()
energy_model.load_state_dict(
    torch.load(
        Path(__file__).with_name("energy_model.pth"),
        map_location="cpu",
        weights_only=True
    )
)
energy_model.eval()


@app.get("/generate_energy")
def generate_energy_image():
    x = torch.randn(1, 3, 32, 32)

    for _ in range(100):
        x = x.detach().requires_grad_(True)

        energy = energy_model(x).sum()
        gradient = torch.autograd.grad(energy, x)[0]

        with torch.no_grad():
            x = x - 0.1 * gradient
            x = x + (2 * 0.1) ** 0.5 * torch.randn_like(x)
            x.clamp_(-1, 1)

    buffer = BytesIO()
    save_image(
        (x.detach() + 1) / 2,
        buffer,
        format="PNG"
    )

    return Response(
        content=buffer.getvalue(),
        media_type="image/png"
    )


# Module 9 and Assignment 5: LLM and RL APIs

from pydantic import BaseModel, Field
from app.llm_model import generate_response
from app.train_rl import shaped_reward


class TextGenerationRequest(BaseModel):

    start_word: str = Field(min_length=1)
    length: int = Field(default=60, ge=1, le=256)


# Module 9: Fine-tuned LLM API

@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):

    generated_text = generate_response(
        request.start_word,
        request.length,
        use_rl=False
    )

    return {
        "generated_text": generated_text
    }


# Assignment 5: Reinforcement learning API

@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest):

    generated_text = generate_response(
        request.start_word,
        request.length,
        use_rl=True
    )

    return {
        "generated_text": generated_text,
        "reward": shaped_reward(generated_text)
    }
