
import torch
from pathlib import Path
from itertools import islice
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm


# Step 1: Training configuration
MODEL_NAME = "openai-community/gpt2"
DATASET_NAME = "berkeley-nest/Nectar"

MAX_LENGTH = 128
NUM_SAMPLES = 100
BATCH_SIZE = 1
EPOCHS = 1
LEARNING_RATE = 5e-5

DEVICE = torch.device("cpu")
MODEL_DIR = Path(__file__).parent / "llm_checkpoint"

torch.manual_seed(42)


# Step 2: Prepare the question-answer dataset
class QADataset(Dataset):

    def __init__(self, samples, tokenizer):
        self.samples = samples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        prompt = sample["prompt"]

        best_answer = min(
            sample["answers"],
            key=lambda x: x["rank"]
        )["answer"]

        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False
        )[-64:]

        answer_ids = self.tokenizer.encode(
            " " + best_answer.strip(),
            add_special_tokens=False
        )

        answer_ids = answer_ids[
            :MAX_LENGTH - len(prompt_ids) - 1
        ]

        answer_ids.append(self.tokenizer.eos_token_id)

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.ones(
                len(input_ids), dtype=torch.long
            ),
            "labels": torch.tensor(labels)
        }


# Step 3: Train the pretrained GPT-2 model
def train_gpt(model, dataloader, optimizer, epochs):

    model.to(DEVICE)
    model.train()

    for epoch in range(epochs):
        total_loss = 0

        progress = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for batch_number, batch in enumerate(progress):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            progress.set_postfix({
                "avg_loss": (
                    f"{total_loss / (batch_number + 1):.4f}"
                )
            })


# Step 4: Load the data and pretrained model
def main():

    print("Loading GPT-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading pretrained GPT-2 model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        use_safetensors=True
    )

    print("Loading Nectar dataset...")
    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    samples = list(islice(
        (
            sample for sample in dataset
            if sample["answers"]
        ),
        NUM_SAMPLES
    ))

    train_dataset = QADataset(samples, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print("Training samples:", len(train_dataset))
    print("Training device:", DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Step 5: Fine-tune the model
    train_gpt(
        model,
        train_loader,
        optimizer,
        EPOCHS
    )

    # Step 6: Save the fine-tuned model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(
        MODEL_DIR,
        safe_serialization=True
    )

    tokenizer.save_pretrained(MODEL_DIR)

    print("Fine-tuning completed")
    print("Model saved to:", MODEL_DIR)


if __name__ == "__main__":
    main()
