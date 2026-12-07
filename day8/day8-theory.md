# Day 8 — Check the Fine-Tuned Model

## Today's goal

On Day 7, we trained a model to answer questions and saved several versions along the way. Each saved version is a **checkpoint**. Today, we compare them on questions they did **not** train on and choose one to carry forward.

![The original model, the model before SFT, and two SFT checkpoints](day8-diagrams/01-models.png)

| Name used here | What it is |
|---|---|
| **Original base** | Qwen3-1.7B-Base before our training. |
| **Pre-SFT** | The model chosen on Day 5: the accepted CPT model, or the original base if CPT was not accepted. |
| **SFT checkpoint** | Pre-SFT with one of the new LoRA adapters saved on Day 7. |

**SFT** means *supervised fine-tuning*: practice using questions paired with good answers. If CPT was not accepted, **original base and pre-SFT are the same model**; do not count them as two independent results.

We use the human-reviewed **validation** questions from Day 6. Leave the **reserved test** set untouched until Day 38. Any numbers below are examples, not your results.

## 1. First read the Day 7 training results

The Day 7 run summary shows training loss and validation loss. **Loss** is a score for how well a model predicts the reference answers; lower is better on the **same** validation examples and scoring method.

| Pattern | What it may mean |
|---|---|
| Training and validation loss both fall | The model is improving on these examples. |
| Training loss falls, validation loss rises | The model may be fitting training answers too closely; check earlier checkpoints. |
| Loss hardly changes | Training may have had little effect. Check settings and labels. |
| Loss becomes `NaN` or rises sharply | The run needs investigation. |

For example, if one SFT checkpoint has validation loss **1.42** and a later one has **1.45**, the earlier one is a good candidate. We still need to read the answers.

Day 7 SFT loss scores **assistant answer tokens**. Day 5 CPT loss scores ordinary text. They measure different tasks, so do not compare their numbers directly. Lower SFT loss also does not prove an answer is correct or helpful.

## 2. Compare the right models

| Comparison | What it helps us see |
|---|---|
| **Pre-SFT vs each SFT checkpoint** | What SFT changed. This is today's main comparison. |
| **Original base vs pre-SFT** | What came before SFT. We examined CPT on Day 5. |
| **Original base vs SFT** | The combined result of the training stages, if CPT was accepted. |

Each SFT adapter must be loaded onto the **exact training parent** recorded on Day 7. A checkpoint name like `checkpoint-63` tells us its training step, but does not identify the parent model by itself.

Use the **same questions**, tokenizer, chat template, and generation settings for each version. The original base model may not understand the chat format well; that behaviour is part of this practical comparison, because it is the format users will send to the finished assistant.

## 3. Fix the questions and settings before generating

Use the approximately **25 human-reviewed questions** reserved from the Day 6 validation split. Do not use a question that was in SFT training. Keep the questions and their references fixed for every model.

Format each user question with the Day 6 chat template and leave the assistant's turn open for generation. An example *shape* is:

```text
<|im_start|>user
What is a food chain?<|im_end|>
<|im_start|>assistant
```

Use the exact template chosen in the project; do not type this illustration into the pipeline as a replacement for the tokenizer's formatting method.

| Setting | Simple example |
|---|---|
| Sampling | Off, so the model picks its most likely next token. |
| Maximum new tokens | 200, to stop runaway output. |
| Assistant end token | The same end-of-message token recorded on Day 6. |

**Greedy decoding** is the name for choosing the most likely next token each time. Fixed settings help us repeat the comparison. Record model revisions, template, token IDs, generation settings, and question IDs.

## 4. Read and score the answers

For each question, place the answers side by side. Apply the **same written checklist** to every model. A simple checklist gives one point each for:

| Criterion | Award 1 point when… |
|---|---|
| Correct | Key claims agree with the reviewed reference or source; verify doubtful claims. |
| Answers the request | It does what the user asked, such as giving two examples when asked for two. |
| Clear | A beginner can understand it. |
| Suitable length | It is complete without unnecessary text. |
| Stops properly | It finishes the answer and produces the intended assistant end token. |

The total is **0–5 per answer**. Set the checklist before seeing the model outputs and keep it the same across models. A reference answer helps, but it is not the only valid wording: different correct explanations may deserve full credit.

If possible, hide model names and mix answer order while scoring. This is a **blind review**, which reduces the chance of favouring a model you expect to win. Save each question, each answer, and its item-by-item scores.

## 5. Count stopping and answer length

Written review tells us a lot; a few simple counts help too.

| Measure | How to calculate it |
|---|---|
| **Stop rate** | Answers that actually emitted the assistant end token before the limit ÷ total answers. |
| **Average length** | Sum of generated answer-token counts ÷ number of answers. |
| **Average checklist score** | Sum of 0–5 scores ÷ number of answers. |
| **SFT validation loss** | Score the SFT checkpoints on the same `sft_validation` examples and answer-token labels. |

![How an emitted end token differs from reaching the token limit](day8-diagrams/02-stopping.png)

**Important:** Measure stop rate using the generated **token IDs**, before or alongside decoding. A library may hide the end marker in the displayed text. Reaching the 200-token limit is **not** a successful stop. A model can also stop for another reason, so record why generation ended.

Use the same method to count length for every model. State whether the end token is included; either choice works if it is consistent. You may also score the original base and pre-SFT on SFT validation answers, but make clear that these versions were not trained for that chat format.

Example results, invented for this lesson:

| Model | SFT validation loss | Stop rate | Average answer length | Average score / 5 |
|---|---:|---:|---:|---:|
| Original base | — | 8% | 200 tokens | 1.4 |
| Pre-SFT | — | 12% | 196 tokens | 1.7 |
| SFT checkpoint A | 1.42 | 96% | 74 tokens | 4.1 |
| SFT checkpoint B | 1.45 | 96% | 70 tokens | 4.0 |

Here, checkpoint A is promising, but we should inspect individual mistakes as well as averages.

## 6. Choose one checkpoint using validation results

Write the **selection rule before inspecting the new answer scores**. For example:

1. Prefer the SFT checkpoint with the highest average checklist score.
2. If scores are close, prefer lower SFT validation loss.
3. If still close, prefer the earlier checkpoint.

Also compare the selected candidate against **pre-SFT** on instruction following and stopping. If no checkpoint clearly helps, record that honestly. Keep the pre-SFT model as a fallback and document any supplied course checkpoint used to continue the project.

![Select a checkpoint using validation results only](day8-diagrams/03-selection.png)

Never choose by looking at the reserved test examples. Doing so would make the final Day 38 check less meaningful. Record the chosen adapter's folder, training step, and its **exact training parent** for the Day 9 merge.

## 7. State what the results cannot tell us

A review of about 25 questions is useful, but small. It may miss types of questions or errors. One person's scores may differ from another's. Teacher-generated training answers may share the teacher's mistakes or style.

In your report, list **gains**, **regressions**, **common mistakes**, and **limitations**. For example: “The stop rate increased, but two answers that were correct before SFT became wrong.” Include individual examples so readers can see the evidence behind the summary.

## Hands-on: today's steps

1. Read the Day 7 loss history and identify checkpoints worth comparing.
2. Write the selection rule and scoring checklist.
3. Load the reviewed **validation** questions. Keep the test set untouched.
4. Record the chat template and generation settings.
5. Generate answers with the original base, pre-SFT, and each available SFT checkpoint. Avoid duplicating the base when it *is* pre-SFT.
6. Score answers using the same checklist, ideally without showing the model names to the reviewer.
7. Count stop rate, answer length, and average checklist score; include SFT validation loss.
8. Select one checkpoint and write down its exact training parent and storage location.
9. Save a report with example answers, the decision, and limitations.

## What belongs in Git?

| Commit to Git | Keep outside Git |
|---|---|
| Evaluation code, checklist, and settings. | Adapter and model weights. |
| Comparison report and selection note. | Full datasets and large generated outputs. |
| Small permitted answer examples and summary counts. | Reserved test examples. |

## Quick self-check

1. **Which comparison best shows SFT's effect?** Pre-SFT versus an SFT checkpoint.
2. **Why use the same template and questions?** To make the model the main difference.
3. **What counts as a successful stop?** The model emits the intended assistant end token before hitting the limit.
4. **Does low validation loss prove an answer is correct?** No; read and check the answers.
5. **Which data chooses a checkpoint?** Validation data, never reserved test data.
6. **What must Day 9 know?** The selected adapter and its exact training parent.

## Next class

**Day 9 — Save and Version Your Model.** We will merge the selected SFT adapter into its training parent, reload the result, and record its model lineage and saved-file details.

## Optional references

- [Hugging Face text generation guide](https://huggingface.co/docs/transformers/en/generation_strategies)
- [Hugging Face chat template guide](https://huggingface.co/docs/transformers/en/chat_templating)
- [Hugging Face PEFT guide](https://huggingface.co/docs/peft/en/index)
