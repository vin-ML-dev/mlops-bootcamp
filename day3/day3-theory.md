# Day 3 — Understand and Prepare Data for CPT

Today we build the text the model will train on tomorrow. Nothing is trained yet.

> **About the numbers here.** Counts and examples in this file are made up or rounded,
> to explain the idea. Your script prints the real ones.

---

## 1. The FineWeb-Edu dataset: fields, metadata and usage terms

### What a corpus is

A **corpus** is a large collection of text used to train a model.

Ours will be about 5 million tokens of prose on one subject.

### What FineWeb-Edu is

**FineWeb-Edu** is a very large collection of English web pages, filtered to keep only the educational-looking ones.

It is free to use and already cleaned up, which is why we use it instead of scraping the web ourselves.

### Where the text came from

It is built from **Common Crawl**, a charity that downloads much of the public web every month and gives the data away.

So every row started as a real web page someone wrote.

### What is in one row

Each row is **one web page**, with eleven columns:

| Column | What it holds |
|---|---|
| `text` | The page's text. **This is what we train on** |
| `id` | A unique identifier |
| `url` | The web address. **This is how we pick a subject** |
| `date` | When the page was collected |
| `dump` | Which monthly collection it came from |
| `file_path` | Where it sits in the stored files |
| `language` | The language found, for us `en` |
| `language_score` | How confident that was |
| `token_count` | How long the text is. **This is how we measure our budget** |
| `score` | The educational rating |
| `int_score` | The same rating, rounded |

Everything except `text` is **metadata** — information *about* the text.

### What the educational rating means

Every page was rated **0 to 5** by a small model, for how educational it looks. Lecture notes score high; a page of adverts scores low.

**FineWeb-Edu only keeps pages that scored 3 or more.** The poor pages were removed before we ever see the data, so the scores you see start at about 3.

We still check the text ourselves. "Scored 3" is not the same as "useful for our project".

### What the usage terms are

The licence is **ODC-By 1.0**: you may use and share the data, including commercially, as long as you **give credit** to the source. Use is also subject to **Common Crawl's terms of use**.

For us that means two things:

- record the dataset name, version and licence in the project
- commit only a **small sample** of the text to Git, never the whole corpus

> **Remember:** `text` is what we train on, `url` picks the subject, `token_count` measures the budget.

---

## 2. Loading a reproducible subset without downloading everything

### Why we cannot download it all

The full dataset is over a billion rows and many terabytes.

### What a sample subset is

The publishers provide smaller ready-made slices. We use **`sample-10BT`**, about 9.67 million rows.

That is still far too big, so we take a slice of the slice.

### What streaming is

**Streaming** means reading rows one at a time over the internet, instead of downloading files first.

Each row arrives, we keep it or drop it, and move on. Nothing large is stored.

For example, we stream 200,000 rows, keep the 4,000 about our subject, and never touch the other 9.4 million.

### What makes a subset reproducible

**Reproducible** means someone else running your script gets the same data.

Four things must be written down:

| What we record | Why |
|---|---|
| Dataset name and subset | Which data |
| Dataset **revision** | Which version, since datasets get updated |
| Our filter settings | Which rows we kept |
| How many rows we read | Where we stopped |

Streaming reads rows in a fixed order, so the first 200,000 rows are the same every time.

> **Remember:** Stream the rows, and write down exactly which slice you took.

---

## 3. Selecting one subject area

### Why one subject

Continued pre-training works by showing the model more text of a particular kind.

Train on 5 million tokens of random web pages and almost nothing changes — the model saw text like that already. Train on 5 million tokens about **one subject** and there is a real change to find on Day 5.

> The subject is what makes tomorrow's work measurable.

### What a filter is

A **filter** is a rule that decides whether to keep a row. It must be written down so somebody can repeat it.

Ours keeps a row if the `url` contains a subject word, or if the `text` contains several of them.

For example, a medical word list: *patient, diagnosis, symptom, clinical, treatment, therapy*.

"I kept the medical-looking ones" is not a rule. A word list, and where you looked for it, is.

### Checking there is enough text

A filter can be too strict. You might stream 200,000 rows and find only 300 matches — far short of 5 million tokens.

So the script counts as it goes and reports how many rows matched and how many tokens that is. If it is short, widen the word list or stream more rows.

> **Remember:** One subject makes the training measurable. The filter is a written rule, and you check it finds enough text.

---

## 4. Inspecting text quality and removing bad examples

### What we remove

| Problem | Example | Why it goes |
|---|---|---|
| **Empty** | `""` | Nothing to learn from |
| **Too short** | "Click here to continue." | Navigation text, not prose |
| **Unsuitable** | A page that is mostly links, or a cookie notice | The model would learn that shape of text, not the subject |
| **Duplicate** | The same article twice | See below |

### What a duplicate is

A **duplicate** is the same text appearing more than once. It happens constantly on the web, when an article is republished or mirrored.

A **near-duplicate** is almost the same text — the same article with a different header.

### Why duplicates matter

- They **waste the budget**. The same article twenty times is not 5 million tokens of variety.
- The model **memorises** text it sees repeatedly, instead of learning the pattern.
- A copy can land in **two different splits**. Then the model trains on text it is later tested on, and the score looks good but means nothing.

The last one is why we remove duplicates **before** splitting.

> **Remember:** Remove empty, very short and unsuitable text, and remove duplicates before you split.

---

## 5. Separating training, validation and reserved test documents

### The three sets

| Set | What it is for | Used on |
|---|---|---|
| **Training** | The text the model learns from | Day 4 |
| **Validation** | Held back, to check progress and choose a checkpoint | Days 4 and 5 |
| **Reserved test** | Held back and **not touched** until the end | Day 38 |

### Why hold text back

A model always predicts text it has seen better than text it has not. So a score measured on training text tells you nothing.

### What leakage is

**Leakage** is when text that should have been held back influences training.

For example, an article sits in training and a copy sits in validation. The model trains on it, is tested on it, and scores beautifully.

> Leakage does not look like a bug. It looks like a good result.

### Keeping related documents together

If you split rows at random, two near-copies can land in different sets — exactly the leakage above.

So we group related documents and put the whole group in **one** split. If one copy goes to training, every copy goes to training.

We group by **website**. Every page from one site goes to the same set.

### Why we split before tokenizing and packing

The split needs whole documents. After packing, several documents are joined inside one block of tokens, and you cannot separate them cleanly any more.

So the order is fixed: **clean, then split, then tokenize and pack.**

> **Remember:** Split whole documents, keep copies in one split, and split before you pack.

---

## 6. Preparing about 5 million training tokens

### What a token budget is

A **token budget** is how much text you train on, counted in tokens. Ours is about **5 million** for training, plus smaller amounts held back.

### How much text that is

5 million tokens is roughly 4 million English words — about the length of forty novels.

That is small for a language model. We are not teaching it English; we are changing what it is used to reading.

We choose 5 million because one pass over it is something a free GPU can finish.

### The held-out data

Two smaller pieces are kept back: a **validation** piece for Days 4 and 5, and a **reserved test** piece for Day 38.

They do not need to be large. A few hundred thousand tokens is plenty to compare two models.

> **Remember:** About 5 million tokens for training, with smaller validation and test pieces held back.

---

## 7. Adding document-ending tokens and packing into fixed-length sequences

### Why we reshape the text

Documents vary wildly in length — one page is 200 tokens, the next 8,000. Training needs every example the same length.

### What a document-ending token is

A special token that marks where one document stops. Our model uses its end-of-text token for this.

Without it, two unrelated documents run together:

```
...the water cycle is complete.Photosynthesis is the process by...
```

The model would learn that one article's last sentence predicts a different article's first. With the marker it learns where a document stops:

```
...the water cycle is complete.<|endoftext|>Photosynthesis is the process by...
```

### What packing is

**Packing** means joining all the documents into one long stream of tokens, then cutting it into equal pieces.

```
document 1 <end> document 2 <end> document 3 <end> document 4 <end> ...
└─── block 1 ───┘└─── block 2 ───┘└─── block 3 ───┘└── block 4 ...
      1024 tokens      1024 tokens      1024 tokens
```

### What a block is

A **block** is one fixed-length piece of that stream — one training example. We use **1024 tokens**, so 5 million tokens becomes about **4,880 blocks**.

Blocks do not line up with documents. One block may hold the end of one document, a whole short document, and the start of a third. The end-of-text tokens inside it mark the boundaries.

### Why pack at all

It wastes nothing. The alternative is one document per example padded to a fixed length — and a 200-token document in a 1024-token example is 80% filler.

### The last block

The stream rarely divides exactly, so the final piece is short.

| Choice | What happens |
|---|---|
| **Drop it** | Lose up to 1023 tokens out of 5 million. This is what we do |
| **Pad it** | Fill the gap and mark those positions to be ignored |

We drop it. The loss is a rounding error, and every block stays genuinely full — so there is **no padding anywhere in our training data**.

> **Remember:** Mark the end of every document, join it all into one stream, cut it into 1024-token blocks, drop the short last piece.

---

## 8. Checking the training labels

A mistake here trains the model on nonsense, with no error message.

### What a label is here

From Day 2: the features are the previous tokens, and the **label is the next token**.

So for a block of 1024 tokens, the labels are the same tokens **shifted along by one**:

| Input token | Label — what should come next |
|---|---|
| `The` | `capital` |
| `capital` | `of` |
| `of` | `France` |
| `France` | `is` |

Every position is a training example, so one block gives 1024 chances to learn.

### Where the labels come from

Nobody writes them. They are a copy of the input, shifted by one.

That is why raw text is enough for continued pre-training, and why no human labels anything. The text is its own answer key.

### What to check

1. **Every block is exactly 1024 tokens.** Not 1023, not 1025.
2. **The labels are the inputs shifted by one.** Shifted the wrong way, the model learns to predict the token it was just given.
3. **The document-ending tokens are present**, in the right places.
4. **No padding is in the blocks** — and if any is, those positions are marked to be ignored.

### Why padding must be ignored

Padding is filler, not something to predict. Left in the labels, the model is taught "after this text, produce filler".

We pack our blocks full, so this should not arise today. It matters on **Day 6**, where instruction examples vary in length and padding is unavoidable.

> **Remember:** Labels are the input shifted by one. Check the block length, the shift, the document boundaries, and that nothing is padding.

---

## Hands-on

**Syllabus task:** Prepare the CPT dataset, inspect tokenized sequences, and save reproducible split metadata. Verify token counts, document boundaries, and training labels.

1. **Stream a slice** of FineWeb-Edu and look at the first rows — the text and all eleven columns.
2. **Apply your subject filter** and check how many rows matched and how many tokens that is.
3. **Clean** the kept rows: drop empty and very short text, and remove duplicates.
4. **Split** into training, validation and reserved test, keeping each website in one split.
5. **Tokenize and pack** into 1024-token blocks, with a document-ending token after every document.
6. **Check** one block: its length, where the document boundaries fall, and that the labels are the inputs shifted by one.
7. **Save** the blocks, and a manifest recording the dataset revision, filter settings, row and token counts, and the tokenizer revision.

If preparation runs past the end of the class, use the supplied processed subset and manifest.

---

## Git

**Syllabus task:** Commit and push the preparation script, dataset-source details, filtering settings, tokenizer revision, split metadata, token counts, and a small permitted sample. Keep the complete processed dataset outside Git.

| Goes in Git | Stays out of Git |
|---|---|
| The preparation script | The packed blocks |
| Dataset name, subset, revision and licence | The full filtered text |
| Your filter settings | |
| The tokenizer revision | |
| Row and token counts per split | |
| A small sample, a few rows of text | |

---

## Next class

**Day 4 — Run Continued Pre-Training:** load the base model on a GPU, record its validation loss *before* training, then train on today's blocks and watch the loss.
