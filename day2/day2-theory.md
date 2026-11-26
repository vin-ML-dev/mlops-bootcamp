# Day 2 — Transformers, Tokens and Context

Use the same model and tokenizer as Day 1: **Qwen3-1.7B-Base**.

> **About the numbers in this file.** Token IDs, probabilities and context limits shown here are
> made up, to explain the idea. Your script prints the real ones. Never quote a number from these
> notes as a result.

---

## 1. The transformer architecture: embeddings and attention

### What a transformer is

A **transformer** is the type of neural network that powers most large language models, including ChatGPT and the one we use.

It uses **attention** to work out which words in a text are most relevant to one another.

This helps it interpret words in context — for example, whether "bank" means a financial institution or the side of a river.

It generates text by predicting the next **token** (a word or part of a word), one at a time.

> The rest of today expands each part of that definition.



<img src="images/00_transformer_architecture.png" alt="What a transformer is" width="400">

*Text becomes token IDs and embeddings. Transformer layers use causal attention, position information and token-wise processing to predict the next token.*

### What a neural network is

A neural network is a long chain of multiplications and additions, applied to numbers.

The numbers it multiplies by are called **parameters**. They start out random, and training finds better values for them.

For example, if a parameter is 3 and the number arriving is 2, the network passes on 6. Real models do that billions of times per token.

Ours has 1.7 billion parameters. All of the model's ability lives in those numbers.



<img src="images/02_neural_network.png" alt="What a neural network is" width="400">

*This tiny calculation illustrates parameters. Real neural networks combine many calculations and nonlinear operations.*

### How text flows through it



1. The tokenizer cuts the text into tokens.
2. Each token is looked up as a number, its token ID.
3. Each ID becomes an embedding.
4. The embeddings pass through a stack of layers, which use attention and position information.
5. The last layer produces a score for every token in the vocabulary. Those become probabilities.



<img src="images/03_flowchart.png" alt="How text flows through it" width="400">

*The tokenizer prepares the text. The model uses the resulting numbers to predict what comes next.*

### What an embedding is

An **embedding** is a list of numbers that represents one token. A list of numbers like this is also called a **vector**.

The ID says *which* token it is. The embedding gives the model something it can calculate with.

Picture a table: the ID is the row number, and the embedding is the row of numbers stored there.

Tokens used in similar ways end up with similar embeddings. That is how the model has any sense that "doctor" and "nurse" are related, while "doctor" and "bicycle" are not. Nobody programmed that in — it came from reading text.

An imaginary embedding might look like `[0.2, -0.5, 0.8]`. Real ones hold hundreds of numbers.



<img src="images/04_embedding_lookup.png" alt="What an embedding is" width="400">

*An ID identifies a token; an embedding is the list of numbers stored for it. The vector shown is made up.*

### What attention is

**Attention** is the step where every token looks at the other tokens and takes in whatever is relevant.

For each position, the model works out how much every other token should contribute, then combines them.

Take this sentence:

> The cat was tired, so it slept.

To handle **"it"**, the model looks back and finds **"cat"**. That connection is attention doing its job.

It is arithmetic, not understanding.



<img src="images/05_attention_links.png" alt="What attention is" width="400">

*Attention gives different amounts of weight to available tokens. These connections illustrate the idea, not measured attention weights.*

### What causal attention is

Our base model uses **causal attention**. A position may use itself and earlier positions, never later ones.

That matches the job: you cannot use the future to predict the future.

For example, to predict the blank in "The cat was tired, so it ___", the model may use every word before the blank, and nothing after it.



<img src="images/06_causal_attention_grid.png" alt="What causal attention is" width="400">

*At a position, causal attention can use that position and earlier ones. Later positions are hidden.*

### Why word order matters

"The dog chased the cat" and "The cat chased the dog" use the same words and mean opposite things.

So each token also carries **position information**, telling the model where it sits in the sequence.



<img src="images/07_word_order.png" alt="Why word order matters" width="400">

*Position information helps the model distinguish different meanings made from the same words.*

### What a layer is

A **layer** is one round of attention, followed by processing each token's numbers on their own.

Layers are stacked, each working on the output of the one before it.

For example, an early layer may notice that "New" and "York" belong together. A later layer can then treat "New York" as a place.

Early layers pick up grammar and which words go together. Later ones build meaning on top.

Our model stacks about 28 layers. Your script prints the exact number.

> **Remember:** Embeddings turn tokens into numbers. Attention lets each position use the information around it.


<img src="images/08_transformer_layer.png" alt="What a layer is" width="400">

*A simplified layer contains attention and token-wise processing. Many layers build on one another; they do not have fixed grammar or meaning roles.*


---

## 2. Next-token prediction, and how a base model generates text

### What next-token prediction is

**Next-token prediction** means guessing which token comes next, given the tokens so far.

The model gives a probability to every token it knows — all 150,000 of them, every step.

For the input "The sky is", it might produce:

| Possible next token | Probability |
|---|---:|
| ` blue` | 60% |
| ` clear` | 25% |
| everything else combined | 15% |

The model never *knows* the answer. It produces a ranked list of guesses.



<img src="images/09_next_token_probabilities.png" alt="What next-token prediction is" width="400">

*The model assigns probabilities to possible next tokens. These percentages are illustrative guesses, not facts about this model.*

### How generation works

1. The model receives your input tokens, called the **prompt**.
2. It calculates probabilities for the next token.
3. A rule picks one token from those probabilities.
4. That token is added to the text.
5. The model predicts again, using the now-longer text.
6. It repeats until it hits a stopping condition — an end token, or the output limit.

So "The sky is" becomes "The sky is blue", then "The sky is blue.", and onwards.

The model does not write a paragraph in one go. It makes one prediction, hundreds of times.



<img src="images/10_flowchart.png" alt="How generation works" width="400">

*Generation is a loop: predict, pick, append, and check whether to stop.*

### What a base model is

A **base model** has been trained to predict text, and nothing else.

It has never been taught that a question deserves an answer.

Ask one to "Explain gravity" and it may explain it, or repeat your words back, or carry on as though writing a textbook. A good answer is possible. It is not guaranteed.

> That is what you saw on Day 1. The model was not broken.



<img src="images/11_flowchart.png" alt="What a base model is" width="400">

*A base model predicts a continuation. It has not necessarily been trained to follow your request as an assistant.*

### Generating is not training

Generating text uses the parameters the model already has. It does not change them.

Nothing you type is learned.

For example, tell the model your name in one request and it has no idea who you are in the next one.

> **Remember:** A base model predicts continuations. It does not automatically behave like a chat assistant.


<img src="images/12_flowchart.png" alt="Generating is not training" width="400">

*In this notebook, generating text does not update model weights. A prompt can affect the current output without becoming training.*


---

## 3. Using the tokenizer to encode and decode text

### What a token is

A **token** is a small piece of text — a whole word, part of a word, punctuation, or whitespace.

Models read and write tokens, never words. **One word does not mean one token.**

Common words are usually one token. Rare and technical words get split into several.

For example, you would expect "the" and "hospital" to be one token each, while "pneumonoultramicroscopic" becomes several pieces. Your script prints the real counts.



<img src="images/13_token_pieces.png" alt="What a token is" width="400">

*Tokens are not the same as words. The actual split depends on the tokenizer.*

### What a tokenizer is

A **tokenizer** is the tool that cuts text into tokens and converts them to IDs, and back again.

Every model has its own. The same sentence gives different tokens on different models.

For example, one sentence may come to 9 tokens on our model and 12 on another. Neither is wrong; they use different vocabularies.



<img src="images/14_flowchart.png" alt="What a tokenizer is" width="400">

*The tokenizer translates between readable text and IDs. This split and these IDs are made up.*

### What a vocabulary is

A **vocabulary** is the full list of tokens a tokenizer knows, each with its ID.

Ours holds roughly 150,000 entries.

For example, if the token `" fun"` sits at position 309 in that list, then 309 is its ID.



<img src="images/15_vocabulary_table.png" alt="What a vocabulary is" width="400">

*A vocabulary lists the known tokens and their IDs. These example entries are imaginary.*

### Encoding

**Encoding** turns text into token IDs.

Imagine a tokenizer splits "Learning is fun." into four pieces:

| Token piece | Token ID |
|---|---:|
| `Learning` | 101 |
| ` is` | 205 |
| ` fun` | 309 |
| `.` | 12 |

That gives `[101, 205, 309, 12]` — a token count of 4.

**Look at the spaces.** They are deliberate. A space usually belongs to the token after it, so `fun` and `" fun"` are two different tokens.



<img src="images/16_encoding.png" alt="Encoding" width="400">

*Encoding produces token IDs. Count the IDs to get the token count; the example split is illustrative.*

### Decoding

**Decoding** turns token IDs back into readable text. It is how generated tokens become an answer a person can read.

Decode the **whole** sequence, not single pieces. Some pieces only make sense joined together.

For example, a long word may arrive as `"Learn"` and `"ing"`. Each piece on its own looks odd. Joined, you get "Learning".

Decoding settings can hide special tokens or change spacing, so check those settings when something looks wrong.



<img src="images/17_flowchart.png" alt="Decoding" width="400">

*Decode the full sequence to recover readable text. Individual pieces can look strange on their own.*

### Why the matching tokenizer matters

The model learned its IDs from one specific tokenizer.

Use a different one and the same text gets different IDs. The model is then reading nonsense.

For example, ID 309 might mean `" fun"` in one tokenizer and `" hospital"` in another. The model cannot tell. It just follows the number it is given.

Always use the tokenizer that belongs to your exact model, and record its **revision** — the identifier of the saved version you used.



<img src="images/18_flowchart.png" alt="Why the matching tokenizer matters" width="400">

*Use the tokenizer saved with the model. This imaginary ID collision shows why matching matters.*

### What to look at

For each piece of text, inspect the original text, the token pieces, the IDs, the token count, and the decoded result.

Compare a plain sentence against text with punctuation, numbers, or unusual words.

**Count the real IDs. Do not estimate from the number of words.**

> **Remember:** Encoding turns text into IDs. Decoding turns IDs back into text. Token counts depend on the tokenizer.


<img src="images/19_flowchart.png" alt="What to look at" width="400">

*Check both directions: what IDs went in, and what readable text came back.*


---

## 4. Context length, sequence length, and token budgets

Four terms, all about tokens, all different.

| Term | What it means |
|---|---|
| **Context length** | The most tokens the model can work with at once |
| **Sequence length** | How many token positions one particular sequence has |
| **Input token count** | The tokens you give the model before it starts generating |
| **Output token budget** | The most new tokens it is allowed to generate |

### The rule to plan with

Ours is about 32,000 tokens — very roughly 24,000 English words, or around 50 pages of a book. Your script prints the exact figure.

> **input tokens + maximum new output tokens ≤ the usable context limit**

Your input count must include any special tokens that get added. Use the limit from your own model's configuration, not a number you remember from a different model.



<img src="images/20_flowchart.png" alt="The rule to plan with" width="400">

*Input and generated output share one context window. Reserve room for the answer before generating.*

### Worked example

Say the limit is **2,048 tokens**:

| Input tokens | Max new output tokens | Total | Fits? |
|---:|---:|---:|---|
| 500 | 300 | 800 | Yes |
| 1,800 | 248 | 2,048 | Yes |
| 1,800 | 400 | 2,200 | **No** |

With 1,800 tokens of input, only 248 remain. To get a longer answer, shorten the input.

As generation runs, the new tokens join the sequence. **A longer input leaves less room for the answer.**



<img src="images/21_budget_window.png" alt="Worked example" width="400">

*2,048 − 1,800 = 248. Asking for 400 new tokens exceeds the available room.*

### Sequence length is not context length

If your input is 120 tokens, its sequence length is 120 — even if the model could handle 32,000.

One is what you actually have. The other is the maximum allowed.

> On **Day 3** we cut text into fixed-length sequences, and on **Day 4** the sequence length is a setting we choose. We pick a small one, because longer sequences cost far more memory to train on.



<img src="images/22_sequence_capacity.png" alt="Sequence length is not context length" width="400">

*Sequence length is current usage; context length is capacity. These example counts are illustrative.*

### What truncation is

**Truncation** means cutting a sequence down to fit a limit.

It happens silently. There is no error. If the important part of your prompt was at the end, it is simply gone — and the model answers confidently without it.

For example, paste a long document and put your question at the very end. The end is what gets cut, so the question disappears and the model answers the document instead.

Check what survived. Do not assume all your text was processed.

> **Remember:** Budget the input and the answer together, including special tokens.


<img src="images/23_truncation.png" alt="What truncation is" width="400">

*When truncation is enabled, some tokens are removed. Which end is cut depends on the settings; inspect the remaining text.*


---

## 5. Special tokens, document-ending tokens, and padding

### What special tokens are

**Special tokens** are tokens with a structural job. They have IDs like any other token, but they mark boundaries or help with processing instead of representing ordinary text.

| Token | What it is for |
|---|---|
| Beginning-of-sequence, if used | Marks where a sequence starts |
| **End-of-sequence (EOS)** | Marks an ending, and usually stops generation |
| **Document-ending token** | Marks where one document ends in a stream of text. Often the EOS token |
| **Padding (PAD)** | Fills unused positions so sequences can share one length |

For example, the end-of-sequence token often looks like `<|endoftext|>` when written out. It is one token with one ID, not twelve characters of text.

Check your own tokenizer for the real strings and IDs. Do not assume every model uses the same markers, or adds them automatically.



<img src="images/24_flowchart.png" alt="What special tokens are" width="400">

*Special tokens have IDs too. The actual markers and automatic insertion rules depend on the tokenizer.*

### What a document-ending token is

It marks where one document stops and the next begins.

Here is why it is needed. Imagine two documents:

> **Document 1:** Plants need sunlight.
> **Document 2:** Rivers carry water.

Join them with no marker and the model sees one continuous text. It would learn that "Plants need sunlight." predicts "Rivers carry water." — a pattern that does not exist.

A document-ending token between them says: *this one stopped here.*

The marker is a token with an ID. It is not a full stop and not a newline.

> **Day 3** adds one at the end of every document before packing.



<img src="images/25_flowchart.png" alt="What a document-ending token is" width="400">

*An ending token marks a boundary between documents. It is distinct from ordinary punctuation; it does not itself block attention across documents.*

### What padding is

A **batch** is a group of sequences processed together. They must all be the same length to go in together.

For example, a batch of 8 prompts is processed in one pass instead of eight separate ones, which is far faster.

So if one sequence has 5 tokens and another has 3, the shorter one gets 2 **padding** tokens.

Padding is filler. It is not content.



<img src="images/26_padding.png" alt="What padding is" width="400">

*Padding fills unused positions so these two sequences can be processed in a rectangular batch.*

### What an attention mask is

An **attention mask** tells the model which positions are real tokens and which are padding.

`1` means a real token. `0` means padding.

A 3-token sequence padded to 5 positions, with padding on the right:



Without the mask, the model would try to learn from filler.

Padding can go on either side. Follow the settings you are given.

EOS and PAD do different jobs, even when a setup reuses the same ID for both.



<img src="images/27_attention_mask.png" alt="What an attention mask is" width="400">

*The padding mask identifies filler positions. Causal attention adds a separate rule that hides future positions.*

### What to inspect

- Which special tokens exist, and their IDs.
- Whether encoding adds any of them automatically.
- Which token stops generation.
- Which token marks document endings, and which is padding.
- Whether decoding shows or hides them.

> **Remember:** End markers mark boundaries. Padding fills space. The mask tells them apart.


<img src="images/28_flowchart.png" alt="What to inspect" width="400">

*Read the actual settings instead of assuming that every tokenizer handles special tokens the same way.*


---

## 6. Temperature, top-p, and output-length limits

The model gives you probabilities. **Generation settings** decide how a token gets picked from them, and when to stop.

None of these settings retrain the model. They only change how its existing output is used.

### What greedy decoding is

**Greedy** means taking the highest-probability token, every step.

Same prompt, same answer, every time.

For example, ask "The capital of France is" ten times and you get "Paris" ten times.



<img src="images/29_flowchart.png" alt="What greedy decoding is" width="400">

*Greedy decoding always chooses a highest-probability candidate at each step. The most likely token is not necessarily factually correct.*

### What sampling is

**Sampling** means picking a token at random, according to the probabilities.

More varied. Not repeatable, unless you fix the random **seed**.

For example, ask the same question three times and you may get three different wordings of the same answer.

A **seed** is the starting number for that randomness. Fix the seed at 42 and the same run gives the same answer again, which is what makes a sampled result reproducible.



<img src="images/30_flowchart.png" alt="What sampling is" width="400">

*Sampling gives more likely tokens more chances, but does not always choose them. A fixed seed helps repeat a run in the same environment.*

### What temperature is

**Temperature** changes how spread out the probabilities are before sampling.

| Temperature | Effect when sampling |
|---|---|
| Below 1, such as 0.3 | High-probability tokens dominate more. Less varied output |
| 1.0 | Leaves the probabilities as they are |
| Above 1, such as 1.2 | Flattens them. Unlikely tokens get a real chance |

For example, with "The sky is" at temperature 0.3 you will almost always get "blue". At 1.2 you may get "clear", "grey", or something stranger.

Two warnings. A low temperature does **not** guarantee correct facts. A high temperature does **not** guarantee creativity.

Temperature and top-p are **sampling** controls. With sampling switched off they do nothing useful, so use the greedy setting you are given rather than setting temperature to zero.



<img src="images/31_temperature.png" alt="What temperature is" width="400">

*Temperature reshapes probabilities before sampling. It does not train the model or guarantee correctness.*

### What top-p is

**Top-p** limits *which* tokens can be picked at all.

Order the tokens from most to least likely. Keep adding them up until the total reaches `p`. Sample only from that set.

| Candidate | Probability | Running total |
|---|---:|---:|
| A | 0.50 | 0.50 |
| B | 0.30 | 0.80 |
| C | 0.15 | 0.95 |
| D | 0.05 | 1.00 |

With `top_p = 0.80`, the model may pick **A or B**.
With `top_p = 0.95`, it may pick **A, B or C**.

Top-p is a probability threshold, not a fixed count. The number of candidates changes at every step.



<img src="images/32_top_p.png" alt="What top-p is" width="400">

*Keep the smallest leading set that reaches the threshold. Top-p controls probability mass, not a fixed number of tokens.*

### What an output-length limit is

A **maximum new tokens** limit caps how much the model may generate after your input.

It is a ceiling, not a target. The model may stop earlier by producing an end token. If it hits the ceiling first, it stops mid-sentence.

For example, ask for an explanation with a limit of 20 tokens and you get something like "Photosynthesis is the process by which plants convert light energy into chemical" — cut off, with no full stop.

Check *which* limit you are setting. A **new-token limit** counts only generated tokens. A **total-length limit** counts input and output together.



<img src="images/33_flowchart.png" alt="What an output-length limit is" width="400">

*The maximum new-token limit counts only the continuation. It is a ceiling: EOS can stop generation sooner.*

### Comparing two settings

Use the same prompt, model revision and tokenizer. Change one thing at a time:

| Setting | Sampling | Temperature | Top-p | Max new tokens |
|---|---|---:|---:|---:|
| A | on | 0.3 | 0.9 | 80 |
| B | on | 1.0 | 0.9 | 80 |

Top-p and the output limit stay fixed, so any difference comes from temperature.

Compare the wording, how relevant it is, whether it repeats, how many tokens it produced, and whether it stopped on its own or ran out of room.

Sampling gives different results each run. One pair of outputs does not prove a setting is better. Record the seed if you can.

> **Remember:** Temperature reshapes the probabilities. Top-p restricts the candidates. The output limit caps the length.


<img src="images/34_flowchart.png" alt="Comparing two settings" width="400">

*Change only temperature. One comparison shows what happened in those runs; it does not prove that one setting is always better.*


---

## 7. CPT on raw text versus SFT on instruction-response examples

Both continue training a model that already exists. Both change its parameters — unlike generation settings, which change nothing.

### What CPT is

**Continued pre-training** carries on with next-token training, using **raw text** — ordinary passages, not arranged as questions and answers.

> Plants use sunlight to make food through photosynthesis. Their leaves absorb light.

The model learns to predict the next token in text like this. That teaches it the words, phrasing and subject matter of one subject.

It does **not** teach it how to answer you.



<img src="images/35_flowchart.png" alt="What CPT is" width="400">

*CPT trains on ordinary subject text. It targets continuation of that text, not specifically question-answer behaviour.*

### What SFT is

**Supervised fine-tuning** trains on **pairs**: an instruction, and the response we want.

> **Instruction:** Explain photosynthesis in one simple sentence.
> **Response:** Photosynthesis is how plants use sunlight to make food.

The instruction sets the situation. The response shows the behaviour we want.

The model is still predicting tokens. But now the examples push it toward answering properly.



<img src="images/36_flowchart.png" alt="What SFT is" width="400">

*SFT uses examples of the response you want for an instruction. Good behaviour still needs evaluation.*

### Side by side

| | CPT | SFT |
|---|---|---|
| Training material | Raw text passages | Instruction-response pairs |
| What it teaches | How text in this subject continues | How to respond to an instruction |
| Purpose here | Adapt prediction to our subject | Improve instruction following |
| Still next-token prediction? | Yes | Yes |
| Guaranteed to help? | **No** | **No** |
| Our days | **3 and 4** | **6 and 7** |



<img src="images/37_cpt_vs_sft.png" alt="Side by side" width="400">

*Both use token prediction, but their training examples and intended outcomes differ.*

### Why in that order

We do CPT first, evaluate it, then choose what to start SFT from.

Predicting subject text better and following instructions better are two different outcomes. Neither one causes the other.

> **Remember:** CPT uses subject text. SFT uses instructions with the responses we want.


<img src="images/38_flowchart.png" alt="Why in that order" width="400">

*CPT is evaluated before choosing the SFT starting point. Better subject prediction does not automatically mean better instruction following.*


---

## Hands-on

**Syllabus task:** Tokenize sample text, inspect token counts and special tokens, and compare model outputs under two generation settings. Check how input length and output limits affect the available context.

1. **Encode** sample text with the course tokenizer. Record the text, token pieces, IDs and count. Then decode the IDs and check what you get back.
2. **Inspect the special tokens** — document endings, the token that stops generation, and padding.
3. **Generate twice** from the same prompt under two recorded settings. Save both outputs and their token counts.
4. **Compare a short and a long input.** For each, work out how much output room is left within the context limit, and whether your requested output budget fits.

Record what you actually observe.


<img src="images/39_flowchart.png" alt="Hands-on" width="400">

*The diagrams explain the ideas. Use the notebook to measure what the actual tokenizer and model do.*


---


