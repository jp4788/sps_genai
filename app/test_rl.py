
import torch
import argparse
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from app.train_rl import shaped_reward, MAX_NEW_TOKENS


# Step 1: Prepare evaluation questions

QUESTIONS = [
    "What is machine learning?",
    "What is an operating system?",
    "What is data science?",
    "What is a computer network?",
    "What is natural language processing?"
]

NUM_SAMPLES = 3


# Step 2: Evaluate the model

def evaluate_model(model_dir):

    torch.manual_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        use_safetensors=True
    )

    model.eval()

    rewards = []

    period_count = 0
    single_line_count = 0
    length_count = 0
    full_format_count = 0

    print("Evaluating model:", model_dir)

    for question in QUESTIONS:

        prompt = f"\n\nHuman: {question}\n\nAssistant:"

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        )

        prompt_length = inputs.input_ids.shape[1]

        for i in range(NUM_SAMPLES):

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

            generated_ids = output[0, prompt_length:]

            response = tokenizer.decode(
                generated_ids,
                skip_special_tokens=True
            ).strip()

            reward = shaped_reward(response)
            rewards.append(reward)

            word_count = len(response.split())

            # Evaluate each format requirement

            if response.endswith("."):
                period_count += 1

            if response and "\n" not in response:
                single_line_count += 1

            if 10 <= word_count <= 30:
                length_count += 1

            if reward == 10.0:
                full_format_count += 1

            print("Question:", question)
            print("Sample:", i + 1)
            print("Response:", response)
            print("Word count:", word_count)
            print("Reward:", reward)
            print("-" * 60)

    # Step 3: Display evaluation results

    total = len(rewards)

    print("\n===== Evaluation Summary =====")
    print("Model:", model_dir.name)
    print("Total responses:", total)

    print(
        "Average reward:",
        round(sum(rewards) / total, 4)
    )

    print(
        "Period compliance:",
        f"{period_count}/{total}",
        f"({period_count / total * 100:.2f}%)"
    )

    print(
        "Single-line compliance:",
        f"{single_line_count}/{total}",
        f"({single_line_count / total * 100:.2f}%)"
    )

    print(
        "Word count compliance:",
        f"{length_count}/{total}",
        f"({length_count / total * 100:.2f}%)"
    )

    print(
        "Full format compliance:",
        f"{full_format_count}/{total}",
        f"({full_format_count / total * 100:.2f}%)"
    )

    print("Reward history:", rewards)


# Step 4: Select the model to evaluate

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["baseline", "rl"],
        default="baseline"
    )

    args = parser.parse_args()

    if args.model == "baseline":
        model_dir = Path(__file__).parent / "llm_checkpoint"
    else:
        model_dir = Path(__file__).parent / "rl_checkpoint"

    evaluate_model(model_dir)
