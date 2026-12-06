# Day 4 — Train the Model on Our Subject Text

## What happens today?

On Day 3, we collected text about one subject and made it into blocks of **1,024 tokens**. We also kept some text aside for checking the model.

Today, we let the model practise on the **training blocks**. We check how it performs **before** training, start the training run, and save the results. We do not use the reserved test set today.

> **Class plan:** A full pass over the data takes longer than class. We will start a run and examine a supplied completed checkpoint later. Numbers below are examples; record the numbers from your own run.

```mermaid
flowchart TD
    A["Day 3: prepared blocks"] --> B["Check a batch"]
    B --> C["Measure base model on validation text"]
    C --> D["Train on training text"]
    D --> E["Save checkpoint and results"]
    E --> F["Day 5: compare models"]
```

## 1. What is continued pre-training?

**Continued pre-training (CPT)** means giving a model that already knows language more reading practice. The model's task is to predict the **next token**, a small piece of text.

For example, given `The patient reported a`, the model tries to predict what comes next. If it predicts the actual next token poorly, training adjusts some of its numbers.

Our text is ordinary writing about one subject, such as articles about health. It does not need a human to write answers for every sentence: the next token in the text is the answer.

| Term | Meaning in this course |
|---|---|
| **Base model** | The original model, before our extra training: Qwen3-1.7B-Base. |
| **CPT** | Extra next-token practice on subject text. |
| **SFT** | A later stage using instruction and response examples to practise answering requests. |

After CPT, the model **may** predict subject text better. That does not by itself mean it will answer questions better. We measure the result on Day 5.

## 2. Load the model on a GPU

A **GPU** is hardware that can carry out many calculations quickly. Its working space is called **GPU memory**, or **VRAM**. Training stops with an *out-of-memory* error if the model and the training work need more space than the GPU has.

A model contains many numbers called **weights** or **parameters**. These are the numbers training can adjust. Loading a model means reading its saved weights and making them available for calculations. Qwen3-1.7B-Base has about **1.7 billion** parameters; `1.7B` means 1.7 billion.

Use the course's configured GPU notebook and record:

| Record | Why it matters |
|---|---|
| Base model name and revision | Identifies exactly which saved model you used. |
| Tokenizer name and revision | The token IDs in Day 3's blocks must mean the same thing today. |
| Package versions | Helps someone repeat the run later. |

**Check the Day 3 manifest before starting.** It records the tokenizer used to make the blocks. A different tokenizer may give the same number ID a different meaning. The recorded model revision should also match the model loaded today.

## 3. Train small LoRA adapters

If we trained **all** 1.7 billion weights, the GPU would also need room for information used to update those weights. That can exceed the memory available in class.

**LoRA** lets us train a much smaller set of added numbers called **adapters**. We keep the original model weights **frozen**, which means they do not change.

```mermaid
flowchart LR
    A["Base model weights: frozen"] --> C["Model predictions"]
    B["LoRA adapters: trained"] --> C
```

Think of the base model as a printed textbook and the adapter as a set of notes added to it. We can change the notes while keeping the printed pages.

| Question | Training all weights | Training LoRA adapters |
|---|---|---|
| What changes? | The base model's weights. | The small added adapters. |
| What needs extra training memory? | Many model weights. | Far fewer adapter weights. |
| What do we save to use the result? | A full trained model. | An adapter **and** its compatible base model. |

An adapter is not a standalone model. Record the **exact base model revision** used with it, and load that revision again when evaluating. LoRA can trade some training flexibility for lower memory use; we check the outcome rather than assuming it works better.

LoRA settings include the **rank** (roughly, how much capacity the adapter has) and **target modules** (where adapters are attached). Use the supplied settings for the course GPU and record any changes. The notebook should print how many parameters are trainable.

## 4. What happens during training?

Training repeats a small cycle:

```mermaid
flowchart TD
    A["Take training blocks"] --> B["Predict the next tokens"]
    B --> C["Measure loss"]
    C --> D["Calculate gradients"]
    D --> E["Update adapter weights"]
    E --> A
```

**Loss** is a score for how far the predictions were from the actual next tokens. When the model gives the correct token a higher chance, the loss is lower. We average the score across many token positions. Compare losses only when the data and calculation method are the same.

A **gradient** tells the training process how to change a trainable number to reduce the loss. The **optimizer** applies that change. The **learning rate** controls how large the change is: too large can make training unstable; too small can make it very slow.

An **optimizer step** is one update of the trainable weights. It may use information from several smaller batches, as we will see next.

## 5. Blocks, batches, accumulation, and one pass

A **block** is one 1,024-token training example from Day 3. A **batch** is a group of blocks that the GPU processes together. The number of blocks it processes at once is the **batch size per device**.

A bigger batch may need too much GPU memory. **Gradient accumulation** lets the program process several small batches and combine their gradients before making **one** optimizer update.

```mermaid
flowchart TD
    A["Small batch 1: calculate gradients"] --> C["Accumulate gradients"]
    B["Small batch 2: calculate gradients"] --> C
    C --> D["One optimizer update"]
```

With one GPU, the usual calculation is:

| Quantity | Example |
|---|---:|
| Blocks processed at once | 8 |
| Small batches combined for one update | 4 |
| **Effective batch size** | **8 × 4 = 32 blocks** |
| Tokens in those blocks | **32 × 1,024 = 32,768 tokens** |

That calculation describes a **full** accumulation group. The last update of a pass can use fewer blocks. With multiple GPUs, the number of devices also enters the calculation.

**One pass**, also called an **epoch**, means seeing each training block once. If we have 4,882 full blocks and use 32 blocks per update, then `4,882 ÷ 32 = 152` full groups **plus 18 blocks left over**. The program might make a 153rd, smaller update or handle the remainder according to its settings. Check the actual update count in the run log.

The **sequence length** in this course is 1,024, matching the Day 3 blocks. Use the learning rate, batch size, accumulation count, and LoRA settings from the course configuration.

> **Key distinction:** A small batch is processed on the GPU once. An optimizer step changes the adapter weights once. Several small batches can contribute to that step.

## 6. Decide how to judge the run before it starts

**Acceptance criteria** are the checks we agree to use when deciding whether the run helped. Write them down **before** seeing the results. That makes it harder to move the goalposts afterward.

Possible course criteria include:

| Check | Example decision rule |
|---|---|
| Subject validation loss | Lower than the base model's loss on the **same** validation blocks. |
| General text | No clear drop on a small, separate general-text check. |
| Run health | No errors or `NaN` losses. |
| Coverage | Completed the planned pass, or clearly recorded where it stopped. |

`NaN` means *not a number*. If loss becomes `NaN`, the calculations have gone wrong.

Use the actual thresholds and settings set for your course project. On Day 5, compare the results with the criteria. If they are not met, the original base model is still available.

## 7. Check the data and measure a starting point

Before a long run, inspect one training batch:

| Check | Expected result |
|---|---|
| Block length | Every block has exactly 1,024 tokens. |
| Labels | In the usual Hugging Face causal model setup, `labels` copy `input_ids`; the model shifts them for next-token loss. |
| No double shift | Your code does not also shift labels manually. |
| Document markers | The correct end-of-text token appears at document endings. |
| Padding | None in Day 3's full blocks. |
| Decoded sample | Turning token IDs back into text gives sensible subject text. |

With the usual shift inside one 1,024-token block, there are **1,023 scored next-token positions** in that block. The end-of-text marker is a real token; do not mistake it for padding.

Next, calculate the **base model's validation loss before training**. This is the starting score for our comparison. Use the same validation blocks, tokenizer, sequence length, and loss calculation when you measure the trained model later. Keep the reserved test set untouched until Day 38.

```mermaid
flowchart LR
    A["Same validation blocks"] --> B["Base model: starting loss"]
    A --> C["Trained model: later loss"]
    B --> D["Compare"]
    C --> D
```

## 8. Watch the run

| Measurement | What it helps us see |
|---|---|
| **Training loss** | How predictions change on text used for training. |
| **Validation loss** | How predictions change on separate subject text. |
| **Tokens processed** | How much training text was actually shown to the model. |
| **Peak GPU memory** | Whether the run fits the GPU. |

Loss may rise and fall between small batches. Look at the overall pattern and the validation checks:

| Pattern | Possible interpretation |
|---|---|
| Both losses fall | The model may be learning useful subject patterns. |
| Training loss falls but validation loss rises | The model may be fitting the training text too closely. |
| Loss becomes `NaN` or shoots upward | Stop and inspect the setup, including the learning rate and data. |

**Count tokens carefully.** At the end of a complete, single pass through the blocks, the number of block tokens shown to the model is `number of training blocks × 1,024`. A shortcut such as `optimizer steps × effective batch size × 1,024` can **overcount** the final smaller update. It can also differ when the code repeats or skips blocks. Use the run log or a counter in the training code for the actual total. “Tokens shown to the model” includes the final token of each block even though, under the usual shift, that position has no next-token target in that block.

If you get an **out-of-memory** error, try a smaller batch processed at once and adjust gradient accumulation to maintain the intended effective batch size. Record the changed settings.

## 9. Save what you need

A **checkpoint** is a saved state from partway through training. Save checkpoints at a practical interval and record their location outside Git.

There are two different goals:

| Goal | What to keep |
|---|---|
| **Use or evaluate the trained adapter** | Adapter weights and configuration, plus the matching base model and tokenizer. |
| **Resume training from the same point** | A full training checkpoint, including the adapter, optimizer state, learning-rate schedule state, update count, and any saved random state. |

A folder containing only adapter files may let you **load** the trained result, but may not let you **resume** an interrupted run in the same way. Check that your saving method keeps the training state before relying on resume. A supplied completed checkpoint is useful for class comparison; label it clearly so you do not confuse its results with your own run.

## Hands-on: today's tasks

1. Open the configured GPU notebook and check that the GPU is available.
2. Read the Day 3 manifest; load the recorded base model and matching tokenizer revisions.
3. Add the supplied LoRA adapters and print the trainable parameter count.
4. Save your acceptance criteria **before** training.
5. Inspect a batch: block length, labels, end markers, padding, and decoded text.
6. Measure and record the base model's validation loss.
7. Start one pass of CPT using the course settings.
8. Watch training loss, validation loss, tokens processed, and GPU memory.
9. Save your checkpoint and distinguish your partial run from the supplied completed checkpoint.
10. Write a run summary for Day 5.

### What goes in the run summary?

- Base model and tokenizer names and exact revisions; Day 3 manifest reference.
- LoRA settings, learning rate, batch size, gradient accumulation, and sequence length.
- Acceptance criteria and the base model's validation loss.
- Actual updates, blocks or tokens processed, loss history, and peak GPU memory.
- Checkpoint location, and whether each result came from **your run** or the **supplied completed run**.

## What belongs in Git?

| Commit to Git | Store outside Git |
|---|---|
| Training notebook or script and settings. | Checkpoint folders and adapter weights. |
| Acceptance criteria and run summary. | Optimizer state and full model weights. |
| Small logs and batch-check notes. | Large data and log files. |

Write down where the checkpoint files are stored.

## Quick self-check

1. **What does CPT practise?** Predicting the next token in subject text.
2. **What does LoRA train?** Small adapters attached to a frozen base model.
3. **What is a small batch?** Blocks processed together on the GPU.
4. **What is an optimizer step?** One update of the trainable adapter weights, possibly using several small batches.
5. **Why check validation loss before training?** To have a fair starting score.
6. **What is needed to resume a run?** A checkpoint with training state, not just adapter weights.

## Next class

**Day 5 — Evaluate the CPT Model.** Compare the original base model with the CPT adapter on the same subject validation text, check a general-text sample, and apply the acceptance criteria. We will also meet **perplexity**, another way to express next-token prediction loss.

## Optional references

- [Hugging Face guide to next-token training](https://huggingface.co/docs/transformers/en/tasks/language_modeling)
- [Hugging Face gradient accumulation guide](https://huggingface.co/docs/transformers/grad_accumulation)
- [Hugging Face guide to training with adapters](https://huggingface.co/docs/transformers/peft)
- [Hugging Face Trainer guide and checkpoint settings](https://huggingface.co/docs/transformers/en/main_classes/trainer)
