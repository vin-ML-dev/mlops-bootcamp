# Day 7 — Teach the Model to Answer

## What are we doing today?

Today we train on the question-and-answer examples prepared on Day 6. This is called **supervised fine-tuning (SFT)**. It helps the model respond like an assistant instead of merely continuing an article.

We start with the model chosen on Day 5, attach a **fresh LoRA adapter**, check the data that reaches the trainer, run a short training job, and save several checkpoints for Day 8.

![How the Day 5 starting model and Day 6 examples lead to SFT checkpoints](day7-diagrams/01-day7-overview.png)

> Numbers below are examples. Your notebook should record the actual settings and results.

## 1. Bring the right model and data

| Bring from earlier days | Use today |
|---|---|
| Day 5 model selection | **Accepted CPT model merged into one checkpoint**, or the **original base model** if CPT was not accepted. |
| Day 6 `sft_train` | Examples the model learns from. |
| Day 6 `sft_validation` | Different examples used to check progress. |
| Day 6 tokenizer and chat template | The format used to turn questions and answers into token IDs. |

Keep the **human-reviewed set** for Day 8 and the **reserved test set** for Day 38. Do not train on either.

Check the Day 5 selection note before loading a model. Use the **same tokenizer revision** used to create the Day 6 token IDs. Check the vocabulary size and the assistant's end-of-message token ID against the Day 6 record. If they do not match, stop and find the mismatch.

If you use the larger course-supplied SFT dataset, record its source and how it was prepared. It needs the same split, template, tokenizer, and label checks as the class examples.

## 2. What exactly does LoRA train?

The starting model contains many weights. **LoRA** adds a much smaller set of trainable weights called an **adapter**. The starting weights remain frozen. That saves GPU memory and gives us a separate adapter to inspect later.

**Start a new SFT adapter.** Do not continue training the adapter used for CPT on Day 4. If CPT was accepted, its changes were already merged into the Day 5 starting model.

![The SFT adapter belongs to its exact Day 5 training parent](day7-diagrams/02-training-parent.png)

The starting model is this adapter's **training parent**. Save its exact identity: model name or folder, revision or checksum, and the Day 5 lineage record. On Day 9, the chosen SFT adapter must be merged into this **same** parent. An adapter file alone is not the whole model.

Use the course's configured GPU notebook and its tested versions of Transformers, Datasets, PEFT and TRL. Record package versions and the number of trainable adapter parameters.

## 3. Choose the training settings

SFT examples have different lengths. On Day 6, we removed any example longer than the allowed **maximum token length**. Today, set the trainer's length limit to at least that length and verify no example is cut. A cut-off answer may lose the token that tells the model to stop.

For this lesson, keep each conversation as its own example. Shorter examples in a batch get **padding**, or filler tokens, so they fit together. Padding must not count toward loss. If the course notebook uses packing instead, check its assistant-only labels and conversation boundaries before training.

| Term | Plain meaning |
|---|---|
| **Batch size per GPU** | How many examples the GPU processes at once. |
| **Gradient accumulation** | How many small batches contribute to one weight update. |
| **Optimizer step** | One update to the trainable adapter. |
| **Epoch** | One pass over all training examples. |
| **Learning rate** | How big each weight update is. |

With **one GPU**, an effective batch size of 16 could come from 8 examples at once and 2 accumulation rounds: `8 × 2 = 16`. If there are 1,000 examples, one pass has **62 full groups of 16 and 8 examples left over**. Depending on the trainer's settings, that last group may make one more update, giving about **63 updates per pass**. Two passes might therefore make about **126 updates**; check the actual run log because the last batch and stopping settings matter.

Use the supplied learning rate, batch size, accumulation, LoRA settings, and epoch count. A small dataset can be memorised if trained for too many passes.

## 4. Inspect the batch the trainer will actually use

On Day 6, we checked the saved examples. Today, the trainer may pad or rearrange them. Inspect **a batch after the trainer prepares it**, before starting training.

The model **reads the user question** to answer it. The loss should score **only the assistant answer and its ending token**. Loss is the number training tries to reduce.

![Which tokens are read and which are scored](day7-diagrams/03-batch-labels.png)

| Part | `attention_mask` | `labels` | Scored? |
|---|---:|---|---|
| User question and prompt markers | `1` | `-100` | No. |
| Assistant answer | `1` | Matching token IDs | Yes. |
| Assistant ending token | `1` | Matching token ID | Yes. |
| Padding | `0` | `-100` | No. |

The value `-100` means **ignore this label when calculating loss**. It does not hide the user question from the model. The model uses the question as context for predicting the answer.

Check that the ending token is present and scored. Some tokenizers use the same ID for padding and an ending marker, so identify padding by **position**, not by ID alone. Check that at least one answer token is scored in each usable example.

In the usual causal-language-model setup, labels align with input token IDs. The model applies the next-token shift when calculating loss. **Do not shift them a second time.** Use the course's label-check helper, decode a couple of examples, and fix any failed check before training.

## 5. Run training and watch the right signals

Training repeats: read a batch → predict answer tokens → measure loss → update the LoRA adapter. Validation checks separate examples without using them for weight updates.

| Signal | What it tells you |
|---|---|
| Training loss | How well the model predicts answers it is practising. |
| Validation loss | How well it predicts answers it did **not** train on. |
| GPU memory | Whether the run fits the GPU. |

Training loss can go down while validation loss starts going up. That may mean the model is fitting the training answers too closely. Earlier checkpoints could then work better. A single rise is not proof: look at the trend and later review actual answers.

If loss becomes `NaN` (not a number) or suddenly rises sharply, stop and check the batch, data, and learning rate.

**Do not compare today's SFT loss directly with Day 4 CPT loss.** SFT scores assistant responses; CPT scored ordinary text. They are different measurements. A lower SFT validation loss also does not prove the answers are factually correct or stop properly. We review those behaviours on Day 8.

## 6. Save several checkpoints

A **checkpoint** is a saved point during training. Save several, for example at the end of each epoch, so Day 8 can compare them. Keep the final checkpoint too. Do not keep only the last one unless the course plan explicitly says to.

| To do this later | What needs to be saved |
|---|---|
| **Load and evaluate** an SFT result | Adapter weights and configuration, its exact training parent, and the tokenizer/template. |
| **Resume interrupted training** | A full training checkpoint with adapter, optimizer and learning-rate schedule state, step count, and saved random state. |

Verify what your saving method actually wrote: an adapter-only save might not contain everything needed to resume. Store checkpoints outside Git, and record each path and update step.

### Your run summary

Record the GPU and package versions; **exact training parent**; tokenizer revision, template and ending token; dataset and example counts; LoRA and training settings; label-check results; actual updates and epoch count; training and validation loss history; peak GPU memory; and all checkpoint locations. Note that the human-reviewed and reserved test sets were unused.

## Hands-on: today's checklist

1. Open the configured GPU notebook and check the GPU and package versions.
2. Read the Day 5 decision; load its chosen starting model and matching tokenizer.
3. Load `sft_train` and `sft_validation`. Leave the reviewed and test sets alone.
4. Add a **fresh** LoRA adapter and record its training parent.
5. Set the course's length, batch, accumulation, learning rate, and epoch settings.
6. Inspect a batch produced by the trainer. Confirm the user prompt and padding are not scored; the answer and ending token are scored.
7. Run the short SFT job. Watch both losses and GPU memory.
8. Save several checkpoints and a run summary for Day 8.

## What belongs in Git?

| Commit to Git | Keep outside Git |
|---|---|
| Training notebook and settings. | Adapter and full training checkpoints. |
| Label-check results and run summary. | Optimizer state and model weights. |
| Loss history and checkpoint locations. | Complete SFT dataset. |

## Quick self-check

1. **Which model starts today's run?** The model chosen on Day 5.
2. **Do we keep training the Day 4 adapter?** No; we add a fresh SFT adapter.
3. **Why record the training parent?** The adapter must later be loaded and merged with the matching model.
4. **Which tokens count toward today's loss?** The assistant answer and ending token.
5. **Does `-100` hide the question from the model?** No; it only removes that label from scoring.
6. **Why save several checkpoints?** Day 8 can compare them and choose one.

## Next class

**Day 8 — Check the Fine-Tuned Model.** We will compare SFT checkpoints, the pre-SFT starting model, and the original base model. We will inspect answers on validation prompts and choose the checkpoint to carry forward.

## Optional references

- [Hugging Face guide to SFT](https://huggingface.co/docs/trl/en/sft_trainer)
- [Hugging Face PEFT guide](https://huggingface.co/docs/peft/en/index)
- [Hugging Face guide to chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
