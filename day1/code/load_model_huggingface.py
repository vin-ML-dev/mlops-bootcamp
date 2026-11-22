import json
from huggingface_hub import model_info
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen3-1.7B-Base"
#model_name = "Qwen/Qwen3-1.7B"


# Load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Get the exact model revision (version ID)
revision = model_info(model_name).sha

prompts = [
    "What is MLOps?",
    "What is the capital of France?",
    "Write one sentence about Python.",
]

results = []

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=100)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("Prompt:", prompt)
    print("Response:", response)
    print("-" * 40)

    results.append({"prompt": prompt, "response": response})

# Save baseline responses
with open("sample_responses.json", "w") as f:
    json.dump({"model": model_name, "revision": revision, "responses": results}, f, indent=2)
