# Day 2: Compare two temperatures. Run: python compare_settings.py
# Requires torch, transformers, and huggingface_hub. CPU generation can be slow.
import json

import torch
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-1.7B-Base"
prompt = "Photosynthesis is"
max_new_tokens = 80
seed = 42

# Load and record the same exact version of the model and tokenizer.
revision = model_info(model_name).sha
print("Loading model:", model_name, "revision:", revision)
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision)
model.eval()
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
input_tokens = inputs["input_ids"].shape[-1]
if input_tokens + max_new_tokens > model.config.max_position_embeddings:
    raise ValueError("Input and output budget exceed the model context limit.")

# Predict without storing information needed only for training.
with torch.inference_mode():
    scores = model(**inputs).logits[0, -1]
    probabilities = torch.softmax(scores.float(), dim=-1)
    top = torch.topk(probabilities, 5)

print("\nTOP 5 NEXT-TOKEN PREDICTIONS")
print("Prompt:", prompt)
for probability, token_id in zip(top.values, top.indices):
    piece = tokenizer.decode([token_id.item()])
    print(repr(piece), "->", round(probability.item() * 100, 1), "%")

# Explicitly use the same end token for generation and stop detection.
eos_id = tokenizer.eos_token_id
settings = {
    "do_sample": True,
    "top_p": 0.9,
    "top_k": 0,  # Disable the extra top-k filter for this temperature/top-p demo.
    "max_new_tokens": max_new_tokens,
    "eos_token_id": eos_id,
    "pad_token_id": eos_id,
}
comparisons = []

for name, temperature in {"A": 0.3, "B": 1.0}.items():
    # The seed helps repeat runs in the same environment, not across all systems.
    torch.manual_seed(seed)
    with torch.inference_mode():
        output = model.generate(**inputs, **settings, temperature=temperature)

    new_tokens = output[0][input_tokens:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    stop_reason = "end token" if new_tokens[-1].item() == eos_id else "output limit"
    print(f"\nSetting {name}: temperature={temperature}")
    print("Output tokens:", len(new_tokens), "| Stopped at:", stop_reason)
    print("Continuation:", answer)
    comparisons.append({
        "setting": name,
        "temperature": temperature,
        "output_tokens": len(new_tokens),
        "stop_reason": stop_reason,
        "answer": answer,
    })

record = {
    "model": model_name,
    "revision": revision,
    "prompt": prompt,
    "input_tokens": input_tokens,
    "add_special_tokens": True,
    "seed": seed,
    "generation_settings": settings,
    "comparisons": comparisons,
}
with open("day2_response_comparison.json", "w", encoding="utf-8") as file:
    json.dump(record, file, indent=2, ensure_ascii=False)
print("\nSaved day2_response_comparison.json")
