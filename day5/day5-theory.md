# Day 5 — Did Continued Pre-Training Help?

## Today's question

On Day 4, we gave our model extra practice with text about one subject. Today we check whether that practice helped on **new text it did not train on**.

We compare two versions:

| Version | What it contains |
|---|---|
| **Base model** | The original Qwen3-1.7B-Base. |
| **CPT model** | The same base model with the Day 4 LoRA adapter attached. |

![Two model versions evaluated with the same validation text](day5-diagrams/01-fair-comparison.png)

**CPT** means *continued pre-training*: more practice at predicting the next piece of text, called a **token**. **LoRA** is the small set of extra model weights we trained on Day 4.

> Any numbers in this lesson are examples. Your report must use the numbers from your own run or clearly identify a supplied course checkpoint.

## 1. Make the comparison fair

If two students take different exams, comparing their scores tells us little. Give both models the **same text** and use the **same scoring method**.

| Keep the same | Why? |
|---|---|
| Tokenizer and its revision | It decides how text becomes token IDs. |
| Validation blocks | Both versions must be tested on the same examples. |
| Block length | Use the Day 3 blocks of 1,024 tokens. |
| Evaluation code and settings | Score the same token positions in the same way. |
| Prompts and generation settings | Needed when comparing written continuations. |

Use the **subject validation set** created on Day 3. The CPT model did not train on it. Keep the **reserved test set** unopened until the final evaluation on Day 38.

If you use a supplied completed checkpoint, write down its base model revision, adapter, training data, and evaluation settings. Do not present its results as if they came from your own partial run.

## 2. Read loss and perplexity

**Validation loss** is a score for next-token prediction on the held-out validation text. If the model gives the actual next token a higher chance, loss tends to be **lower**.

**Perplexity** expresses the same prediction result on another scale. For the usual average next-token cross-entropy loss:

```text
perplexity = exp(loss)
```

`exp` is a calculator or programming function. You do not need to calculate it by hand. Lower is better for both scores **when the evaluation setup is the same**.

| Example model | Subject validation loss | Perplexity, approximately |
|---|---:|---:|
| Base | 2.00 | 7.39 |
| Base + CPT adapter | 1.90 | 6.69 |

In this *made-up example*, the CPT version predicts the subject validation text better. The difference in loss is **0.10 lower**, and perplexity is about **0.70 lower**. Perplexity is **not** a percentage and does **not** tell us whether an answer is factually correct.

![Lower loss and perplexity on the same text](day5-diagrams/02-loss-perplexity.png)

**Check:** compare scores only when the tokenizer, text, scoring positions, and evaluation procedure match. A score reported by a different project may not be comparable.

## 3. Look at what the models write

A **prompt** is the starting text you give a model. A **continuation** is what the model writes next. Because these are base models, use prompts that begin a passage of text rather than expecting them to answer like a chat assistant.

For example, with the prompt `The solar system contains`, compare how the two versions continue it.

1. Write a small list of subject prompts and general prompts **before** looking at results.
2. Give each version the **same** prompts.
3. Use the same generation settings, such as a maximum of 100 new tokens.
4. Read the outputs side by side and save a few representative examples.

For a simple repeatable check, turn **sampling off**. This is often called *greedy decoding*: the model chooses its most likely next token each time. If you turn sampling on, record its settings and random seed; a seed can help repeat a run but does not guarantee identical outputs on every setup.

Look for relevant vocabulary, staying on topic, repetition, and claims that sound plausible but are wrong. A handful of good continuations is useful evidence to discuss, but it is too small to prove improvement.

## 4. Check whether general text got worse

A **regression** means the model got worse at something. Extra practice on one subject can sometimes hurt performance on other kinds of text.

Make a small **general-text evaluation set**: pages outside your chosen subject that neither model trained on during this project. Keep it separate from the reserved test set. Prepare it with the **same tokenizer, document-ending token, block length, and scoring method** as the subject validation data. Check that copies of these pages did not enter training.

Then score **both** models on this same general set:

| Example model | Subject loss | General-text loss |
|---|---:|---:|
| Base | 2.00 | 2.40 |
| Base + CPT adapter | 1.90 | 2.42 |

Here subject loss improved by **0.10**, while general loss rose by **0.02**. The small general-text sample cannot show every possible regression. Whether this change is acceptable depends on the criteria you wrote down on Day 4; do not invent a new pass mark after seeing the numbers.

## 5. Keep the goal of CPT clear

CPT trained the model to **predict subject text**. It did not train it to follow instructions or give short, helpful answers.

| Stage | Main practice |
|---|---|
| **CPT (Day 4)** | Continue ordinary subject text. |
| **SFT (Days 6–7)** | Learn from instructions paired with suitable responses. |

If the CPT model continues a question with more article-like text, that alone is not evidence that CPT failed. Today's main measure is performance on held-out text. Better prediction also does not guarantee correct facts; review any generated claims separately.

## 6. Record what you found

Write a short comparison report, including results that did **not** go as hoped.

| Report item | Example of what to write |
|---|---|
| Gain | “Subject validation loss changed from 2.00 to 1.90.” |
| Regression | “General-text loss changed from 2.40 to 2.42.” |
| Observation | “In 5 of 8 fixed prompts, the CPT continuation stayed on topic longer.” |
| Limitation | “The general-text set was small; these prompts were judged by one reader.” |

A **limitation** tells readers where your evidence is less certain. For example, one subject validation set cannot tell us how the model performs on every website or on every task.

## 7. Choose the model for the next stage

On Day 4, you recorded **acceptance criteria**: rules for deciding whether the CPT run helped enough. Apply those same rules today.

![Decision based on the previously recorded criteria](day5-diagrams/03-decision.png)

Use a small checklist in your report:

| Criterion from Day 4 | Result | Met? |
|---|---|---|
| Subject validation loss improves | Enter your measured values | Yes / No |
| General-text result meets the stated limit | Enter your measured values | Yes / No |
| Run and token coverage meet the plan | Enter actual processed tokens | Yes / No |
| Run has no serious errors | Enter what you checked | Yes / No |

If **all the criteria you set** are met, carry the CPT version forward. Otherwise carry the original base model forward. If you have no usable data for a required criterion, record it as **not verified** and explain the decision; do not silently mark it as passed.

Write down which model you chose and why. If the supplied checkpoint was evaluated, say so explicitly.

## 8. If CPT was accepted, merge and verify it

This step applies **only if** you chose the CPT version.

Normally, using that version requires two parts: **base model + LoRA adapter**. **Merging** combines the adapter's changes into the base weights so you can load one resulting model for the next stage.

![Base model and accepted adapter merged into one model](day5-diagrams/04-merge-check.png)

Load the **exact base model revision** recorded when the adapter was trained. After merging:

1. Save the merged model, its configuration, and the matching tokenizer.
2. Load the saved model from disk as a fresh model.
3. Score it on the **same subject validation blocks** used for the base-plus-adapter version.
4. Compare the losses. They should be very close, allowing for small numerical differences from saving or number formats.

For illustration, losses of **1.9012** and **1.9015** are close. If the difference is large, check the model revision, tokenizer, merge process, and evaluation settings before using the saved model. A fixed prompt can provide an additional check, but it does not replace the loss comparison.

Record the **model lineage**, meaning how this model was made: base revision → Day 3 data manifest → Day 4 adapter and settings → Day 5 decision → merged checkpoint.

Store large model files outside Git and record their location. If CPT was **not** accepted, skip merging and record the original base model revision as the starting point for SFT.

## Hands-on: what to do

1. Load the Day 3 subject validation blocks and prepare a small separate general-text set.
2. Record tokenizer revision, block length, evaluation code, prompts, and generation settings.
3. Score the base model on both sets. Calculate loss and perplexity.
4. Attach the Day 4 adapter to the matching base revision; score it with the same procedure.
5. Generate and review continuations from the same fixed prompts.
6. Write a comparison report: gains, regressions, sample outputs, and limitations.
7. Apply the Day 4 acceptance criteria and record your decision.
8. If accepted, merge the adapter, save the model and tokenizer, reload, and check its loss.
9. Keep the reserved test set unused.

## What goes into Git?

| Commit to Git | Keep outside Git |
|---|---|
| Evaluation notebook or script. | Adapter and merged model weights. |
| Fixed prompts and evaluation settings. | Large evaluation data and outputs. |
| Comparison report and decision. | Reserved test set. |
| Model lineage and merge verification. | |

## Quick self-check

1. **Which text is our main check today?** The subject validation text from Day 3.
2. **What must stay the same for both models?** The text, tokenizer, scored positions, and evaluation procedure.
3. **Is lower perplexity better?** Yes, on the same evaluation setup.
4. **Does lower loss prove the model gives correct answers?** No; it measures next-token prediction.
5. **What if the Day 4 criteria are not met?** Carry the original base model forward.
6. **Why reload after merging?** To confirm the saved model still performs like base plus adapter.

## Next class

**Day 6 — Prepare Instruction Data for SFT.** We will make instruction-and-response examples so the model can practise answering requests in the later SFT stage.

## Optional references

- [Hugging Face guide to perplexity](https://huggingface.co/docs/transformers/en/perplexity)
- [Hugging Face guide to generation settings](https://huggingface.co/docs/transformers/en/generation_strategies)
- [Hugging Face PEFT guide to merging adapters](https://huggingface.co/docs/peft/en/developer_guides/lora#merge-lora-weights-into-the-base-model)
