# json: lets us save data to a .json file
import json

# model_info: gets details about a model from Hugging Face (like its version ID)
from huggingface_hub import model_info

# AutoTokenizer: converts text into numbers (tokens) the model understands
# AutoModelForCausalLM: loads a model that generates text, one token at a time
from transformers import AutoTokenizer, AutoModelForCausalLM

# The name of the model on Hugging Face (Base version)
model_name = "Qwen/Qwen3-1.7B-Base"
# Instruct version (remove the # to use it instead)
#model_name = "Qwen/Qwen3-1.7B"


# Download (first time only) and load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
# Download (first time only) and load the model
model = AutoModelForCausalLM.from_pretrained(model_name)

# Get the exact version ID of the model, so we know which version we used
revision = model_info(model_name).sha

# A list of questions (prompts) to send to the model
prompts = [
    "What is MLOps?",
    "What is the capital of France?",
    "Write one sentence about Python.",
]

# An empty list to store each prompt and its response
results = []

# Repeat the steps below for each prompt
for prompt in prompts:
    # Convert the prompt text into tokens (numbers); "pt" means PyTorch format
    inputs = tokenizer(prompt, return_tensors="pt")
    # Ask the model to generate up to 100 new tokens
    outputs = model.generate(**inputs, max_new_tokens=100)
    # Convert the output tokens back into readable text, removing special tokens
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Show the prompt on the screen
    print("Prompt:", prompt)
    # Show the model's response on the screen
    print("Response:", response)
    # Print a line to separate each result
    print("-" * 40)

    # Add this prompt and response to the results list
    results.append({"prompt": prompt, "response": response})

# Open (or create) the file sample_responses.json in write mode
with open("sample_responses.json", "w") as f:
    # Save the model name, version ID, and all responses into the file
    # indent=2 makes the file easy to read
    json.dump({"model": model_name, "revision": revision, "responses": results}, f, indent=2)
