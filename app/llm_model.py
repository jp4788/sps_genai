
import torch
from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForCausalLM


# Step 1: Define model checkpoint paths

APP_DIR = Path(__file__).parent

LLM_MODEL_DIR = APP_DIR / "llm_checkpoint"
RL_MODEL_DIR = APP_DIR / "rl_checkpoint"


# Step 2: Load the selected model

@lru_cache(maxsize=1)
def load_model(model_dir):

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        use_safetensors=True
    )

    model.eval()

    return tokenizer, model


# Step 3: Generate a response

def generate_response(question, length, use_rl=False):

    if use_rl:
        model_dir = RL_MODEL_DIR
    else:
        model_dir = LLM_MODEL_DIR

    tokenizer, model = load_model(model_dir)

    prompt = f"\n\nHuman: {question}\n\nAssistant:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    prompt_length = inputs.input_ids.shape[1]

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=length,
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
    )

    return response.strip()
