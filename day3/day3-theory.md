# Day 3 — Prepare Text for Continued Pre-Training

## What are we doing today?

Today, we prepare the text that our model will learn from in the next class. **We do not train the model today.**

A **language model** is a computer program that learns patterns in text. One way it learns is by trying to predict the next small piece of text.

**Continued pre-training**, or **CPT**, means giving an already-trained model more text to learn from. In this course, that extra text will focus on one subject.

Think of a student who already knows how to read. To help them learn science, you give them science books. In a similar way, we give our model more text about our chosen subject.

Today, we will:

1. Read part of a large text collection.
2. Keep text about one subject.
3. Remove poor-quality text and repeated copies.
4. Set aside some text for checking the model later.
5. Turn the remaining text into pieces ready for training.

> Example counts in this lesson are for explanation. Your script should report the actual counts.

---

## 1. Understand the dataset

### Three words to know first

| Word | Simple meaning |
|---|---|
| **Dataset** | A collection of data. Here, the data is text from web pages. |
| **Document** | One piece of text, such as an article or a web page. |
| **Corpus** | A collection of documents used for language-model training. |

Our goal is to build a small corpus about one subject.

### What is FineWeb-Edu?

**FineWeb-Edu** is a large dataset of English web text selected because it looks educational.

Its text comes from **Common Crawl**, an organisation that collects publicly available web pages. FineWeb-Edu has already gone through filtering, so we do not need to collect web pages ourselves.

We still need to check that the text is useful for our project.

### What does one row contain?

Imagine the dataset as a spreadsheet. Each **row** is one document. Each **column** gives us something about that document.

Start with these three columns:

| Column | Simple meaning |
|---|---|
| `text` | The actual words on the page. This is what the model learns from. |
| `url` | The page's web address. It can give us clues about the subject. |
| `token_count` | A length estimate counted using the dataset's tokenizer. We will count again using our model's tokenizer. |

The other columns are useful for tracking and checking the data:

| Column | Simple meaning |
|---|---|
| `id` | The document's identifying code. |
| `date` | When the page was collected. |
| `dump` | The collection batch it came from. |
| `file_path` | Where the original data is stored. |
| `language` | The detected language. `en` means English. |
| `language_score` | How confident the language detector was. |
| `score` | An estimate of how educational the text is. |
| `int_score` | The educational score rounded to a whole number. |

These details about the text are called **metadata**. A book's title and author are metadata; the story is its content.

### Does an educational score guarantee good text?

No. The scoring system aims to rate educational value on a scale from 0 to 5. FineWeb-Edu keeps the higher-rated material, around level 3 and above.

The score is an automatic estimate. A page can look educational and still be unrelated to our subject or contain mistakes.

### What about usage rules?

The dataset card lists the **ODC-By 1.0 licence** and **Common Crawl's terms of use**. Keep the source, version and licence details in your project, and follow the linked terms when using or sharing text.

For this course, put only a small, permitted sample in Git. A small sample is not automatically permission to share any text.

> **Remember:** Learn from `text`. Use the other columns to select, check and track it.

---

## 2. Read a small part of the dataset

### Why not download everything?

The full dataset is much larger than we need. Downloading it would use too much time and storage.

We use a smaller published part called **`sample-10BT`**. It contains about 10 billion tokens, so we only read part of that too.

### What is streaming?

**Streaming** means reading data gradually over the internet without downloading the whole dataset first.

Think of checking books from a large shelf one at a time:

1. Read one document.
2. Decide whether it fits our rules.
3. Keep it or skip it.
4. Move to the next document.

For example, we might read 200,000 rows and keep 4,000 useful ones. These are example numbers, not a target or guarantee.

Streaming saves storage, but the rows we read still use internet data. We also need storage for the documents we keep.

### What does reproducible mean?

**Reproducible** means someone can repeat our steps and get the same result.

Think of a recipe: “use some ingredients” is hard to repeat. Exact ingredients and steps are much easier.

Record:

| Detail | What it tells another person |
|---|---|
| Dataset name and subset | Where we started. |
| Dataset revision | The exact saved version we used. |
| Filtering and cleaning rules | Which documents we kept. |
| Reading order and stopping rule | Which part we read and where we stopped. |
| Split settings and any random seed | How we divided the documents. |

A **random seed** is a fixed starting number that helps repeat choices made randomly by a program.

Streaming alone does not guarantee the same result. The version, order and processing settings must also stay the same.

> **Remember:** Read only what you need, and record how you selected it.

---

## 3. Choose one subject

### Why focus on one subject?

We have a small training budget. Focusing on one subject gives the model repeated exposure to that subject's vocabulary and writing style.

It also gives us a clear question to check later: **Did the model improve on new text about this subject?**

Improvement is something we measure, not something we assume.

### What is a filter?

A **filter** is a rule for keeping or rejecting a document.

Suppose we choose health-related text. Our word list might be:

`patient`, `diagnosis`, `symptom`, `clinical`, `treatment`, `therapy`

An example rule could be:

- Keep a document if its web address contains one of these words, **or**
- keep it if its text contains at least three different words from the list.

Use the same matching rules each time. For example, record whether uppercase and lowercase letters count as the same.

This is only a starting rule. Keywords can make mistakes, so read some of the selected documents yourself.

### What if we do not find enough text?

The script should report how many documents it read, how many it kept, and their estimated token total.

If the total is too small, read more rows or carefully add useful words to the filter. Check the results again and record any changes.

> **Remember:** Pick one subject, write a clear selection rule, and check what it keeps.

---

## 4. Remove poor-quality and repeated text

### What should we remove?

| Problem | Example | Why remove it? |
|---|---|---|
| Empty text | A blank document. | There is nothing to learn from. |
| Very short text | “Click here to continue.” | It gives little useful subject information. |
| Unhelpful text | A page mostly made of menus, links or cookie notices. | It is not the kind of writing we want. |
| Repeated text | The same article saved twice. | It uses our budget without adding much variety. |

Write down the minimum length and other cleaning rules. Do not rely only on “this looks bad.”

### What is a duplicate?

A **duplicate** is another copy of the same text.

A **near-duplicate** is almost the same text. For example, two copies of an article might have different headings but the same paragraphs.

Repeated copies can make the model practise a few articles too much. They can also make our later checks misleading if one copy is used for learning and another for testing.

Remove exact duplicates and check for near-duplicates **before dividing the data into sets**.

> **Remember:** Keep useful text with variety. Remove repeated copies before splitting.

---

## 5. Divide the documents into three sets

### Why do we need separate sets?

Imagine giving students an exam containing the exact questions they practised. A high score may show memorisation rather than understanding.

We also need to check our model on text it did not learn from during this training run.

| Set | Simple purpose | When we use it |
|---|---|---|
| **Training** | Text the model learns from. | Day 4. |
| **Validation** | Separate text used to check progress and choose a saved model. | Days 4 and 5. |
| **Reserved test** | Separate text saved for the final check. | Day 38. |

A **checkpoint** is a saved version of the model during training.

“Held-out text” simply means text kept out of training. Both validation and test text are held out.

### What is leakage?

**Leakage** happens when information meant for evaluation gets used during training or model selection in a way it should not.

For example, an article is in training and a copy is in validation. The validation result may look better because the model has already practised that text.

Keep the reserved test set out of training and out of decisions about which model to choose.

### Keep related documents together

In this course, all pages from the same website go into the same set.

For example, if one website goes into training, its other pages must not go into validation or test.

This helps reduce overlap. It does **not** catch articles copied onto different websites, so duplicate checks are still needed.

### Split whole documents first

Later, we will join text into training blocks. Divide the documents before doing that, so a document cannot be mixed across sets.

The order is:

1. Clean the documents and remove duplicates.
2. Split whole documents into training, validation and test.
3. Turn each set into tokens and blocks separately.

> **Remember:** Training teaches. Validation checks progress. The reserved test is for the final check.

---

## 6. Prepare about 5 million training tokens

### What is a token?

A **token** is a small piece of text that a model works with. It can be a whole word, part of a word, or punctuation.

A **tokenizer** is the tool that breaks text into these pieces and turns them into numbers called **token IDs**.

For example, a tokenizer might split `Cats sleep.` into pieces like `Cats`, ` sleep` and `.`. The exact pieces depend on the tokenizer.

**Tokens are not the same as words.** Use the tokenizer that belongs to your chosen model.

### What is a token budget?

A **token budget** is the amount of text we plan to use, measured in tokens.

Our training target is **about 5 million tokens**. We also need separate validation and reserved test text.

This is a small amount compared with the text used to train a model from the beginning. We are giving an existing model extra practice.

The target helps keep the classroom experiment manageable. Training time still depends on the model, settings and **GPU**, the computer hardware used to speed up training.

### Which token count should we trust?

Use the dataset's `token_count` for an early estimate. For the final budget, count with **our model's tokenizer**, including document-ending tokens added during preparation.

After packing, also record how many tokens were kept and how many were dropped.

Keep smaller validation and test sets. A few hundred thousand tokens each can be a starting point for this exercise, but useful coverage and variety matter too.

> **Remember:** Aim for about 5 million training tokens, plus separate text for evaluation.

---

## 7. Mark document endings and make equal-sized blocks

### Why change the shape of the data?

Web pages have different lengths. For this exercise, we prepare equal-sized training examples called **blocks**.

Each block will contain **1,024 tokens**. This is a choice for our training setup, not a rule that all training must follow.

### Add an ending marker

Before joining documents, add the model's special **end-of-text token** after each one. It means “this document ends here.”

In this illustration, `[END]` stands for that special token:

```text
Plants need sunlight. [END] Water can freeze into ice. [END]
```

Do not type `[END]` as ordinary text in the real data. Use the correct special token ID from the model's tokenizer.

The marker tells the model where a document ends. By itself, it does not stop the model from looking at earlier tokens in the same block.

### What is packing?

**Packing** means joining tokenized documents and cutting the result into equal-sized blocks.

Do this separately for each set:

1. Turn each document into tokens.
2. Add its ending token.
3. Join the token sequences.
4. Take 1,024 tokens for the first block, then the next 1,024, and so on.

Here is a tiny example using blocks of **4 tokens**. Each letter represents one token, and `[END]` is one token too.

| Item | Tokens |
|---|---|
| Document 1 with ending | `A B C [END]` |
| Document 2 with ending | `D E [END]` |
| Document 3 with ending | `F G H [END]` |
| Packed block 1 | `A B C [END]` |
| Packed block 2 | `D E [END] F` |
| Leftover piece | `G H [END]` |

Notice that block 2 contains tokens from two documents. A block boundary does not have to be a document boundary.

### Why pack?

**Padding** means adding filler to make an example longer.

If a 200-token document is placed alone in a 1,024-token block, it needs 824 filler positions. Packing uses that space for more real text instead.

### What happens to the last short piece?

For this exercise, we drop it. If we pack each set as one continuous stream, we drop at most 1,023 tokens per set.

For example, exactly 5,000,000 tokens make **4,882 full blocks**, with **832 tokens left over**.

Our saved blocks therefore contain no padding.

**Implementation note:** Carry leftover tokens forward between processing batches. Dropping a remainder after every small batch can waste much more text.

> **Remember:** Add ending tokens, pack each set separately, and keep full 1,024-token blocks.

---

## 8. Check what the model is asked to predict

### What is a label?

A **label** is the correct answer used during training.

For our language model, the task is: **given the text so far, predict the next token.**

For this simple example, pretend each word is one token:

| Text available to the model | Correct next token: the label |
|---|---|
| `The` | `cat` |
| `The cat` | `is` |
| `The cat is` | `sleeping` |

The text already contains the answers. Nobody needs to write a separate answer for every position.

The model must only use earlier tokens to make each prediction. It must not see the answer ahead of time.

### What does “shift by one” mean?

It means matching a prediction at one position with the actual token at the **next** position.

For the token sequence `The cat is sleeping`, the prediction targets are `cat`, then `is`, then `sleeping`.

### Important: the training code may do the shift for you

In the usual Hugging Face causal-language-model setup, the saved `labels` are a copy of `input_ids`. The model handles the one-position shift when calculating the training error.

**Do not manually shift the labels again if the model already does it.** Check the setup you are using.

With the usual shift inside a 1,024-token block, there are **1,023 next-token comparisons**. The final token has no next token available inside that block.

### What should we check?

| Check | What we want |
|---|---|
| Block length | Exactly 1,024 tokens. |
| Prediction targets | Each prediction is compared with the next token, with the shift applied once. |
| Document endings | The correct special token appears at document boundaries. |
| Padding | None in today's packed blocks. |
| Readable text | Converting token IDs back to text gives the expected content. |

Converting token IDs back into text is called **decoding**. Decode a sample block to inspect it yourself.

### Why must padding be ignored?

Padding is filler. If it appears in other training setups, it should not count as an answer the model must learn.

In common Hugging Face setups, ignored label positions use `-100`, meaning “do not score this position.” Real ending tokens should not be ignored just because padding happens to use the same token ID.

We will revisit padding on Day 6, when examples can have different lengths.

> **Remember:** The answer is the next token. Make sure the shift happens once and only once.

---

## Hands-on: what to do today

**Goal:** Prepare the CPT data, inspect a few examples, and save enough details to repeat the work.

1. **Read a small sample.** Stream rows from FineWeb-Edu and inspect their text and columns.
2. **Choose a subject.** Apply your written filter and check some matches yourself.
3. **Clean the text.** Remove empty, very short, unsuitable and repeated documents.
4. **Create the three sets.** Keep each website in one set and check for copies across sets.
5. **Count the tokens.** Use the model's tokenizer and aim for about 5 million training tokens.
6. **Pack each set separately.** Add ending tokens and create full 1,024-token blocks.
7. **Inspect a block.** Decode it, check its length and endings, and verify how labels are handled.
8. **Save the blocks and preparation details.** Record actual document, token and block counts for each set.

### What is a manifest?

A **manifest** is a small record of how the dataset was prepared. Think of it as the recipe saved alongside the result.

Include:

- Dataset name, subset, revision and licence details.
- Subject words and exact filtering rules.
- Cleaning and duplicate-removal rules.
- Reading order, stopping rule and number of rows read.
- Website grouping, split assignments and any random seed.
- Tokenizer name and revision.
- Ending token and block size.
- Document and token counts per set, full block counts, and dropped-token counts.

If preparation takes longer than the class, use the supplied processed subset and its manifest.

---

## Git: what to save in the project

**Git** tracks changes to project files. A **commit** saves a version of those files. A **push** uploads your commits to the project's remote repository.

Commit and push the preparation code and the details needed to repeat the work.

| Put in Git | Keep outside Git |
|---|---|
| Preparation script. | Complete collected or filtered text. |
| Dataset source and licence details. | Full packed token blocks. |
| Filtering and cleaning settings. | Large generated data files. |
| Tokenizer revision and split metadata. | |
| Document, token and block counts. | |
| Manifest and a small permitted text sample. | |

---

## Quick self-check

1. **Which field contains the text the model learns from?** `text`.
2. **Why remove duplicates before splitting?** To reduce repeated practice and prevent copies appearing in different sets.
3. **Which set checks progress during training?** Validation.
4. **When do we use the reserved test set?** At the final evaluation on Day 38.
5. **How long is each block in this exercise?** 1,024 tokens.
6. **What does the model learn to predict?** The next token.

---

## Next class

**Day 4 — Run Continued Pre-Training**

We will load the **base model**, meaning the model before our extra training, onto a GPU.

First, we will measure its **validation loss**: a number showing how wrong its predictions are on validation text. Lower is generally better when comparing the same task and data.

Then we will train on today's blocks and check how that number changes.

---

## Reference links

These are optional background reading; you do not need to read them before completing the lesson.

- [FineWeb-Edu dataset card and usage terms](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [Hugging Face guide to next-token language-model training](https://huggingface.co/docs/transformers/en/tasks/language_modeling)
