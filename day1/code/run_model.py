# Day 1: Run the base model and save its first answers.
#
# Run it with:   python run_model.py
#
# What this does:
#   1. Finds out the exact version of the model
#   2. Loads the model
#   3. Asks it a few questions
#   4. Saves the questions, the answers and the settings into a file
#
# The answers will look bad. That is expected.
# This is a BASE model: it only knows how to guess the next word.
# Nobody has taught it to follow instructions yet. We do that on Day 7.


import json
import os


# ----------------------------------------------------------------------
# SETTINGS - you can change these
# ----------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"

# How many words (roughly) the model is allowed to write for each answer.
MAX_NEW_TOKENS = 100

# Set this to True if your computer cannot download the model today.
# The script will then write fake answers, so you can still finish the
# class and commit your work. Run it again properly at home.
DRY_RUN = False


# The questions we ask. Do not change these later in the course:
# on Day 8 we ask the SAME questions again and compare the answers.
QUESTIONS = [
    "Explain what an API is in two short sentences.",
    "List three reasons to use Docker. Answer with a numbered list and nothing else.",
    "What does the acronym HTTP stand for?",
    "Answer with exactly one word. What colour is the sky on a clear day?",
]


# ----------------------------------------------------------------------
# STEP 1: Find the exact version of the model
# ----------------------------------------------------------------------
# A model name like "Qwen3-1.7B-Base" is not enough. The files behind
# that name can be updated. The "revision" is a long code that points at
# one exact version, so we can prove later which one we used.

print("STEP 1: Looking up the model version")

if DRY_RUN:
    revision = "dry-run-no-version"
else:
    from huggingface_hub import HfApi

    model_info = HfApi().model_info(MODEL_NAME)
    revision = model_info.sha

print("   model:   ", MODEL_NAME)
print("   revision:", revision)
print()


# ----------------------------------------------------------------------
# STEP 2: Load the model
# ----------------------------------------------------------------------
# The tokenizer cuts text into small pieces called tokens.
# The model turns those tokens into new tokens - that is the answer.

print("STEP 2: Loading the model (the first time this takes a few minutes)")

if not DRY_RUN:
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

print("   done")
print()


# ----------------------------------------------------------------------
# STEP 3: Ask the questions
# ----------------------------------------------------------------------

print("STEP 3: Asking the questions")
print()

results = []

for question in QUESTIONS:

    if DRY_RUN:
        answer = "(dry run - no real answer)"
    else:
        # Turn the question into tokens the model can read
        inputs = tokenizer(question, return_tensors="pt")

        # Let the model write its answer
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,                      # always pick the most likely word
            pad_token_id=tokenizer.eos_token_id,
        )

        # Turn the tokens back into text
        full_text = tokenizer.decode(output[0], skip_special_tokens=True)

        # The model repeats the question before its answer, so cut it off
        answer = full_text[len(question):].strip()

    print("Q:", question)
    print("A:", answer)
    print("-" * 60)

    results.append({"question": question, "answer": answer})


# ----------------------------------------------------------------------
# STEP 4: Save everything
# ----------------------------------------------------------------------
# We save the settings together with the answers. Without the settings,
# the answers cannot be compared with anything later.

print()
print("STEP 4: Saving the results")

os.makedirs("outputs", exist_ok=True)

record = {
    "model": MODEL_NAME,
    "revision": revision,
    "model_type": "base model (not taught to follow instructions)",
    "settings": {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
    },
    "dry_run": DRY_RUN,
    "results": results,
}

with open("outputs/baseline_responses.json", "w") as f:
    json.dump(record, f, indent=2)

print("   saved outputs/baseline_responses.json")


# Also save a version that is easy to read
with open("outputs/baseline_summary.md", "w") as f:
    f.write("# Day 1 - First answers from the base model\n\n")
    f.write("Model: " + MODEL_NAME + "\n\n")
    f.write("Revision: " + revision + "\n\n")
    f.write("Max new tokens: " + str(MAX_NEW_TOKENS) + "\n\n")

    for item in results:
        f.write("## " + item["question"] + "\n\n")
        f.write("```\n" + item["answer"] + "\n```\n\n")

print("   saved outputs/baseline_summary.md")
print()
print("Now open outputs/baseline_summary.md and read the answers.")
print("Then write what you noticed in OBSERVATIONS.md")
