# Day 6 — Make Examples That Teach the Model to Answer

## What are we doing today?

On Days 3–5, the model practised continuing ordinary text. Today, we make examples that show it **how to answer a user**. We will train on these examples on **Day 7**.

This training stage is called **supervised fine-tuning (SFT)**. A good example has a question or instruction from a user and a helpful response from the assistant.

| User asks | Assistant responds |
|---|---|
| “What is a food chain?” | “A food chain shows how energy passes from one living thing to another…” |

![A source passage becomes a checked question and answer](day6-diagrams/01-example-pipeline.png)

We will make a small practice batch in class, about **50–100 examples**. Use the supplied larger dataset for the full SFT run if your class provides one. All counts below are teaching examples; record your actual counts.

## 1. What does SFT teach?

The model still predicts the next token, a small piece of text. The difference is the kind of text it sees:

| Stage | Example material | What we want it to learn |
|---|---|---|
| **CPT** (Day 4) | Articles about our chosen subject. | Predict text about that subject. |
| **SFT** (Day 7) | User requests paired with good answers. | Respond to requests in an assistant's style and finish the response. |

Good examples matter more than simply making many examples. The model can learn mistakes, unclear wording, and repetitive answers too.

## 2. Use a teacher model and a source passage

A **teacher model** is a model that helps us draft examples. Our smaller model will later be the **student** that learns from them.

We give the teacher a short **passage** from a Day 3 document. Then we ask it to write **one question and one answer** supported by that passage. This is called *grounding*: we can check the answer against its source.

1. Choose a passage and note which document it came from.
2. Ask the teacher for a question a learner could ask on its own.
3. Ask for a short answer using only facts supported by the passage.
4. Read the question and answer next to the passage. Reject unsupported claims.

**Example teacher instruction:**

```text
Using the passage below, write ONE question a learner could ask
without seeing the passage. Answer it clearly in 2–4 sentences.
Use only facts supported by the passage.

Return:
QUESTION: ...
ANSWER: ...

PASSAGE:
{passage}
```

`{passage}` is replaced by a real passage. Test this instruction on **3–5 passages** and read every result before generating the full class batch.

For **our assistant**, the final training example contains the user's stand-alone question and the assistant's answer. The source passage stays in the preparation records for checking; users of this assistant will not be asked to paste the passage. Because the student will not see the passage, avoid questions whose answers require hidden context such as “What does the paragraph say?”

## 3. Check permission to use and share the material

Check the terms for **both** sources before using or publishing generated examples:

| Source | What to record |
|---|---|
| FineWeb-Edu text | Dataset licence (ODC-By 1.0), attribution information, and Common Crawl's terms. |
| Teacher model | Its name, revision, licence, and any terms affecting use or redistribution of outputs. |

The exact teacher model is chosen by the course; do not assume that every model has the same terms. Keep a generated example outside Git unless you have checked that sharing it is allowed. A “small sample” is not automatically permitted.

## 4. Keep a record of every example

A **manifest** is a record of how we made the dataset. Save the exact teacher prompt, teacher model and revision, generation settings, source terms, and the number of examples kept and rejected.

For each example, record at least:

| Field | Meaning |
|---|---|
| `id` | Unique example ID. |
| `source_id` and `source_url` | Which Day 3 document supplied the passage. |
| `source_site` | The website, used to check split boundaries. |
| `split` | `train`, `validation`, or `test`, inherited from the source. |
| `instruction` | The question the user would ask. |
| `response` | The assistant's proposed answer. |

Retain a way to find the **exact passage** used to check the answer, such as its source ID and passage location. A URL alone may later point to changed content.

## 5. Remove poor examples

Teacher output needs checking. Remove or repair examples with these problems:

| Problem | Example | Why it matters |
|---|---|---|
| Missing part | No answer after `ANSWER:`. | The example is incomplete. |
| Repeated question | Two copies of the same question. | Adds little variety. |
| Nearly repeated question | “What is a cell?” and “What’s a cell?” | Almost the same practice twice. |
| Hidden context | “What does this passage mean?” | A user will not see the passage. |
| Unsupported answer | A date or fact absent from the source. | Teaches a claim we have not checked. |
| Confusing answer | A response too vague for a learner. | Teaches an unhelpful answer style. |

For simple duplicate checks, make questions lowercase and tidy spaces and punctuation before comparing them. This catches obvious repeats, but a person should also inspect a sample of reworded questions.

Check a sample of answers **against their saved passages**. Record how many you reviewed and how many were unsupported. Automatic checks may help find candidates, but they do not replace reading the source.

## 6. Keep training and evaluation separate

On Day 3, we placed whole websites in **training**, **validation**, or **reserved test**. An example should inherit its source document's split.

![Instruction examples inherit their source document splits](day6-diagrams/02-inherit-splits.png)

| Source document | New example belongs in |
|---|---|
| Day 3 training | SFT training. |
| Day 3 validation | SFT validation or human review. |
| Day 3 reserved test | Reserved test; **do not generate or inspect these today**. |

Do not train SFT on an example made from a Day 3 validation or test document. That would expose held-out material to training and make later results less trustworthy. Check that copied passages from different websites do not cross sets, too.

Prepare a small **human-reviewed validation set** of about **25 examples** for Day 8. For each, a person checks that the question stands alone and the answer is correct, complete, and clear. Record the criteria, reviewer, and date. Avoid using the reserved test set for this review.

## 7. Format the messages for the model

The model sees a sequence of tokens, so we need to mark where a **user** message ends and an **assistant** message begins. A **chat template** adds those markers.

An illustrative Qwen-style example is:

```text
<|im_start|>user
What is a food chain?<|im_end|>
<|im_start|>assistant
A food chain shows how energy passes between living things.<|im_end|>
```

The final `<|im_end|>` marks the end of the assistant's message. The course's **actual model, tokenizer, and template settings** decide the exact formatting; inspect a formatted example rather than typing this illustration into the training data by hand.

Use the tokenizer selected on Day 5. Check that each special marker in your chosen template is already recognised as the intended special token. If a marker is missing, pause and fix the template or tokenizer setup before making training data. Adding new vocabulary requires deliberate changes to the model and how it is saved.

## 8. Check the length before training

On Day 7, examples have a maximum length in tokens. **Truncation** means cutting off tokens when an example is too long. Cutting from the end could remove part of the answer or its ending marker.

For this class:

1. Format the **full** user and assistant messages.
2. Count their tokens with the chosen tokenizer.
3. Remove examples that exceed the maximum length, and count how many you removed.
4. Confirm every kept example still has the complete answer and assistant ending marker.

Short answers should make this uncommon, but check rather than assume.

## 9. Score the answer, while still showing the question

During training, the model needs to **read the question** so it can answer it. But we want the training error, called **loss**, to count only the assistant's answer and its ending marker. This is **assistant-only loss**.

![The model reads the user prompt but is scored on the assistant response](day6-diagrams/03-answer-mask.png)

Two arrays serve different jobs:

| Position | Can the model read it? (`attention_mask`) | Does its label count toward loss? |
|---|---:|---|
| User question and prompt markers | Yes (`1`) | No (`-100`). |
| Assistant answer | Yes (`1`) | Yes (its token IDs). |
| Assistant ending marker | Yes (`1`) | Yes (its token ID). |
| Padding filler | No (`0`) | No (`-100`). |

`-100` is the usual Hugging Face label value for **ignore this position**. **Padding** is filler used to make examples in a batch the same length. Some tokenizers reuse an end token as a pad token, so ignore padding by its **position**, not by its token ID. Otherwise you could accidentally ignore a real answer-ending token.

The table is a simplified picture. In the actual causal model, next-token targets are shifted **once** when loss is calculated. Follow your trainer's expected label format; do not manually shift labels if the trainer or model already shifts them.

Inspect one prepared batch before Day 7 training:

- Decode a formatted example and find the user and assistant messages.
- Confirm user and padding labels are `-100`.
- Confirm answer and ending-marker labels are real token IDs.
- Confirm padding positions have attention mask `0`.
- Confirm at least one answer token is actually scored.

## Hands-on: today's tasks

1. Select passages from the Day 3 **training** split. Preserve their source IDs and split labels.
2. Record source-text and teacher-model terms.
3. Test the generation prompt on 3–5 passages; revise it if needed.
4. Generate about 50–100 examples and save the teacher settings.
5. Remove malformed, repeated, unsupported, and passage-dependent examples.
6. Prepare about 25 **validation** examples checked by a person. Keep them out of training.
7. Format examples with the tokenizer and chat template selected on Day 5.
8. Remove examples too long for the Day 7 maximum length.
9. Build assistant-only labels and inspect a batch.
10. Save the dataset and manifest for Day 7. Use the supplied larger dataset if class generation is incomplete.

### What belongs in the manifest?

Record the teacher name, revision, licence and settings; exact generation prompt; source-text terms; counts before and after each filter; source document IDs and splits; human-review results; tokenizer and template; maximum length; removed long examples; and label-check results.

## Git: what to save

| Commit to Git | Keep outside Git |
|---|---|
| Generation and preparation scripts. | Complete generated dataset. |
| Teacher prompt and settings. | Large formatted and tokenized files. |
| Source and licence notes, split rules. | Model weights. |
| Chat template and label-check notes. | Reserved test examples. |
| A small sample **only if sharing is permitted**. | |

## Quick self-check

1. **What two parts make an SFT example?** A user request and an assistant response.
2. **Why give the teacher a passage?** To make an answer that we can check against its source.
3. **Where does a new example get its split?** From its source document.
4. **Should we use Day 3 test documents today?** No; keep them reserved.
5. **Why remove an example that's too long?** Cutting its end can remove part of the answer or ending marker.
6. **Does the model read a question labeled `-100`?** Yes; that label only keeps the question out of the scored targets.
7. **What should be scored?** The assistant's answer and ending marker.

## Next class

**Day 7 — Fine-Tune the Model.** We will take the starting model selected on Day 5, add a fresh LoRA adapter, check a batch, and train on today's examples.

## Optional references

- [Hugging Face guide to chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- [Hugging Face guide to supervised fine-tuning](https://huggingface.co/docs/trl/en/sft_trainer)
- [FineWeb-Edu dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
