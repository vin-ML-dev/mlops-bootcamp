# Day 2: Explore tokens without loading model weights.
# Run: python explore_tokens.py (requires transformers and huggingface_hub).
import json

from huggingface_hub import model_info
from transformers import AutoConfig, AutoTokenizer

model_name = "Qwen/Qwen3-1.7B-Base"
revision = model_info(model_name).sha
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
config = AutoConfig.from_pretrained(model_name, revision=revision)
print("Model:", model_name, "| Revision:", revision)
print("Model context limit:", config.max_position_embeddings, "tokens")

print("\nTEXT, TOKENS, AND DECODED TEXT")
token_examples = []
for text in ["Learning is fun.", "for i in range(10): print(i)", "pneumonoultramicroscopic"]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    pieces = tokenizer.convert_ids_to_tokens(ids)
    decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    print("\nText:", text)
    print("Count:", len(ids), "| IDs:", ids)
    print("Token pieces:", pieces)
    print("Decoded:", decoded)
    token_examples.append({
        "text": text, "count": len(ids), "ids": ids,
        "pieces": pieces, "decoded": decoded,
    })
print("Token pieces may display special symbols for spaces or bytes.")

print("\nSPECIAL TOKENS AND DOCUMENT ENDINGS")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print("Special tokens:", tokenizer.special_tokens_map)
print("EOS ID:", tokenizer.eos_token_id, "| Padding ID:", tokenizer.pad_token_id)
plain_ids = tokenizer.encode("Hello.", add_special_tokens=False)
with_special_ids = tokenizer.encode("Hello.", add_special_tokens=True)
print("Without automatic special tokens:", plain_ids)
print("With automatic special tokens:", with_special_ids)

# Append the EOS ID to mark each document ending explicitly.
document_ids = []
for text in ["Plants need sunlight.", "Rivers carry water."]:
    document_ids += tokenizer.encode(text, add_special_tokens=False)
    document_ids.append(tokenizer.eos_token_id)
print("Document IDs:", document_ids)
print("Documents with endings:", tokenizer.decode(document_ids, skip_special_tokens=False))

print("\nPADDING AND ATTENTION MASK")
batch = tokenizer(["Plants need sunlight.", "Hello."], padding=True)
for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
    print("IDs:", ids, "| Mask:", mask)
print("Mask: 1 = real input; 0 = padding excluded as attention context.")

print("\nINPUT AND OUTPUT BUDGETS")
budget = 2048  # Classroom limit, not the model's maximum context length.
planned_output = 300
budget_checks = []
for label, text in {
    "short": "Explain photosynthesis in one sentence.",
    "long": "Explain photosynthesis in one sentence. " * 600,
}.items():
    input_count = len(tokenizer.encode(text, add_special_tokens=True))
    available_output = max(0, budget - input_count)
    fits = input_count + planned_output <= budget
    print(label, "| Input:", input_count, "| Available output:", available_output,
          "| Planned output fits:", fits)
    budget_checks.append({
        "input": label, "input_tokens": input_count,
        "input_exceeds_budget": input_count > budget,
        "available_output_tokens": available_output, "answer_fits": fits,
    })

long_text = "Explain photosynthesis in one sentence. " * 600
full_ids = tokenizer.encode(long_text, add_special_tokens=True)
cut_ids = tokenizer.encode(long_text, add_special_tokens=True, truncation=True, max_length=128)
print("Truncation:", len(full_ids), "tokens reduced to", len(cut_ids))
print("Truncation removes text; inspect what remains:", tokenizer.decode(cut_ids))

report = {
    "model": model_name, "revision": revision,
    "context_length": config.max_position_embeddings,
    "token_examples": token_examples,
    "example_add_special_tokens": False,
    "budget_add_special_tokens": True,
    "special_tokens": tokenizer.special_tokens_map,
    "eos_token_id": tokenizer.eos_token_id,
    "pad_token_id": tokenizer.pad_token_id,
    "padding_side": tokenizer.padding_side,
    "document_ids": document_ids,
    "padding_example": dict(batch),
    "classroom_budget": budget, "planned_output": planned_output,
    "budget_checks": budget_checks,
}
with open("day2_token_report.json", "w", encoding="utf-8") as file:
    json.dump(report, file, indent=2, ensure_ascii=False)
print("\nSaved day2_token_report.json")
