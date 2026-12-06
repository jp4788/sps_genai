
import torch
import random
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


# Step 1: Reinforcement learning configuration

MODEL_DIR = Path(__file__).parent / "llm_checkpoint"
OUTPUT_DIR = Path(__file__).parent / "rl_checkpoint"

DEVICE = torch.device("cpu")

NUM_EPISODES = 30
MAX_NEW_TOKENS = 60
LEARNING_RATE = 1e-5
REWARD_BASELINE = 5.0

torch.manual_seed(42)
random.seed(42)


# Step 2: Prepare training prompts

PROMPTS = [
    "What is artificial intelligence?",
    "What is deep learning?",
    "How does a neural network work?",
    "What is Python?",
    "What is reinforcement learning?",
    "What is cloud computing?",
    "What is a database?",
    "What is supervised learning?",
    "What is an algorithm?",
    "What is computer vision?"
]


# Step 3: Define the shaped reward function
# Target format:
# A concise, single-line response ending with a period.

def shaped_reward(response):

    response = response.strip()

    if not response:
        return -5.0

    reward = 0.0
    words = response.split()

    # Reward for ending with a period
    if response.endswith("."):
        reward += 4.0

    # Reward for a single-line response
    if "\n" not in response:
        reward += 3.0

    # Reward for concise answers
    if 10 <= len(words) <= 30:
        reward += 3.0

    return reward


# Step 4: Policy gradient loss

def compute_loss(logp, weights):

    return -(logp * weights).mean()


# Step 5: Generate a response and collect log probabilities

def generate_episode(model, tokenizer, question):

    prompt = f"\n\nHuman: {question}\n\nAssistant:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    prompt_length = inputs["input_ids"].shape[1]

    # Sample actions from the current policy
    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_ids = output[:, prompt_length:]

    response = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )

    # Calculate log probabilities of sampled actions
    logits = model(
        input_ids=output
    ).logits

    logits = logits[:, prompt_length - 1:-1, :]

    log_probs = torch.log_softmax(
        logits,
        dim=-1
    )

    selected_log_probs = log_probs.gather(
        dim=-1,
        index=generated_ids.unsqueeze(-1)
    ).squeeze(-1)

    return response, selected_log_probs


# Step 6: Reinforcement learning training

def main():

    print("Loading Module 9 fine-tuned model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        use_safetensors=True
    ).to(DEVICE)

    # Disable dropout while retaining gradients
    model.eval()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    reward_history = []

    print("Starting reinforcement learning...")
    print("Training device:", DEVICE)
    print("Training episodes:", NUM_EPISODES)

    for episode in range(NUM_EPISODES):

        question = random.choice(PROMPTS)

        optimizer.zero_grad()

        response, logp = generate_episode(
            model,
            tokenizer,
            question
        )

        # Calculate the format reward
        reward = shaped_reward(response)

        # Apply a fixed reward baseline
        weights = torch.full_like(
            logp,
            reward - REWARD_BASELINE
        )

        # Calculate policy gradient loss
        loss = compute_loss(logp, weights)

        # Update model parameters
        loss.backward()
        optimizer.step()

        reward_history.append(reward)

        avg_reward = sum(
            reward_history[-5:]
        ) / len(reward_history[-5:])

        print(
            f"Episode {episode + 1}/{NUM_EPISODES} "
            f"| Reward: {reward:.2f} "
            f"| Avg Reward: {avg_reward:.2f} "
            f"| Loss: {loss.item():.4f}"
        )

        print("Question:", question)
        print("Response:", response)
        print("Word count:", len(response.split()))
        print("-" * 60)

    # Step 7: Save the RL-trained model

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_pretrained(
        OUTPUT_DIR,
        safe_serialization=True
    )

    tokenizer.save_pretrained(OUTPUT_DIR)

    # Step 8: Display training results

    print("Reinforcement learning completed")
    print("Model saved to:", OUTPUT_DIR)

    print("Reward history:", reward_history)

    print(
        "Overall average reward:",
        sum(reward_history) / len(reward_history)
    )

    print(
        "First 5 episodes average reward:",
        sum(reward_history[:5]) / len(reward_history[:5])
    )

    print(
        "Last 5 episodes average reward:",
        sum(reward_history[-5:]) / len(reward_history[-5:])
    )

    print(
        "Full format compliance:",
        reward_history.count(10.0),
        "/",
        NUM_EPISODES
    )


if __name__ == "__main__":
    main()
