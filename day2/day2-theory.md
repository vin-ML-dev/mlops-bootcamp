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

A **Transformer** is a type of AI architecture that helps LLMs understand and generate language. **Attention** is a key mechanism inside it that helps LLMs connect related words.

Let’s build the idea step by step.

**1. Why do words need context?**

Look at these two sentences:

- “I deposited money in the **bank**.”
- “I sat beside the river **bank**.”

The word “bank” is the same, but its meaning changes. To interpret it, we need the surrounding words: **money** or **river**.

An LLM needs a way to make those connections too.

**2. Attention helps make those connections**

Attention lets an LLM give **more weight to relevant words** when processing a particular word.

When processing “bank” in the first sentence, it can give more weight to “money.” In the second sentence, it can give more weight to “river.”

Think of attention as a **highlighter that changes depending on which word you are trying to understand**.

Under the hood, the model:

1. Compares a word with the available words.
2. Calculates scores for how relevant they are.
3. Uses those scores to mix information from the words.

These connections are learned during training. Nobody manually tells the model, “Always connect bank with money.”

**3. So what does a Transformer do?**

A Transformer uses attention repeatedly to build a richer representation of the text.

A simplified journey looks like this:

1. **Break text into tokens:** small pieces, often words or parts of words.
2. **Turn tokens into numbers:** an LLM processes numerical representations of tokens.
3. **Include position information:** word order matters.
4. **Apply attention and other processing layers:** build connections and transform the information.
5. **Produce an output:** for example, predict the next token in a response.

When tokens attend to other tokens in the same text, this is called **self-attention**.

With **multiple attention heads**, the model can learn several kinds of connections at once. For example, one head might connect a describing word with the thing it describes, while another might connect a pronoun with the person it refers to. These roles are learned, not assigned in advance.

**The key distinction:** attention is a mechanism for combining relevant information. A Transformer is the whole model architecture that uses that mechanism.

Many LLMs use Transformers to generate text one token at a time.


It generates text by predicting the next **token** (a word or part of a word), one at a time.


<img src="images/transformer_attention_simple.png" alt="What a transformer is" width="800">

*Text becomes token IDs and embeddings. Transformer layers use causal attention, position information and token-wise processing to predict the next token.*

### What a neural network is

A neural network is a long chain of multiplications and additions, applied to numbers.

The numbers it multiplies by are called **parameters**. They start out random, and training finds better values for them.

For example, if a parameter is 3 and the number arriving is 2, the network passes on 6. Real models do that billions of times per token.

Ours has 1.7 billion parameters. All of the model's ability lives in those numbers.



<img src="images/02_neural_network.png" alt="What a neural network is" width="800">

*This tiny calculation illustrates parameters. Real neural networks combine many calculations and nonlinear operations.*

### How text flows through it



1. The tokenizer cuts the text into tokens.
2. Each token is looked up as a number, its token ID.
3. Each ID becomes an embedding.
4. The embeddings pass through a stack of layers, which use attention and position information.
5. The last layer produces a score for every token in the vocabulary. Those become probabilities.



<img src="images/03_flowchart.png" alt="How text flows through it" width="600">

*The tokenizer prepares the text. The model uses the resulting numbers to predict what comes next.*

### What an embedding is

An **embedding** is a list of numbers that represents one token. A list of numbers like this is also called a **vector**.

The ID says *which* token it is. The embedding gives the model something it can calculate with.

Picture a table: the ID is the row number, and the embedding is the row of numbers stored there.

Tokens used in similar ways end up with similar embeddings. That is how the model has any sense that "doctor" and "nurse" are related, while "doctor" and "bicycle" are not. Nobody programmed that in — it came from reading text.

An imaginary embedding might look like `[0.2, -0.5, 0.8]`. Real ones hold hundreds of numbers.



<img src="images/04_embedding_lookup.png" alt="What an embedding is" width="800">

*An ID identifies a token; an embedding is the list of numbers stored for it. The vector shown is made up.*

### What attention is

**Attention** is the step where every token looks at the other tokens and takes in whatever is relevant.

For each position, the model works out how much every other token should contribute, then combines them.

Take this sentence:

> The cat was tired, so it slept.

To handle **"it"**, the model looks back and finds **"cat"**. That connection is attention doing its job.

It is arithmetic, not understanding.



<img src="images/05_attention_links.png" alt="What attention is" width="800">

*Attention gives different amounts of weight to available tokens. These connections illustrate the idea, not measured attention weights.*

### What causal attention is

Our base model uses **causal attention**. A position may use itself and earlier positions, never later ones.

That matches the job: you cannot use the future to predict the future.

For example, to predict the blank in "The cat was tired, so it ___", the model may use every word before the blank, and nothing after it.

**Attention, Self-Attention, and Causal Attention**

These mechanisms help LLMs use context when processing text.

The correct spelling is **causal attention**, not “casual attention.”

**1. What is attention?**

Attention helps a model give **more weight to relevant information** when processing a token.

A **token** is a small piece of text, often a word or part of a word.

For example:

> “I deposited money in the bank.”

When processing “bank,” attention can give more weight to “money.” This helps the model interpret what “bank” means in this sentence.

Think of attention as a **highlighter for useful clues**.

**2. What is self-attention?**

Self-attention means that tokens get information from tokens in the **same text**.

For example:

> “The cat sat on the mat.”

When processing “sat,” the model can use other tokens in that sentence to build its representation.

It is called **self-attention** because the text provides its own context.

There are two common forms:

- **Full, or bidirectional, self-attention:** each token can attend to all tokens in the input, including earlier and later ones.
- **Causal self-attention:** each token can attend only to itself and earlier tokens.

**3. What is causal attention?**

Causal attention blocks access to **future tokens**.

Using the same sentence:

> “The cat sat on the mat.”

When processing “sat”:

- **Allowed:** “The,” “cat,” and “sat.”
- **Blocked:** “on,” “the,” and “mat.”

Think of reading a sentence with a sheet of paper covering everything after the current word.

A **causal mask** applies this restriction inside the model.

**4. Why do text-generating LLMs use causal self-attention?**

Most text-generating LLMs predict text **one token at a time**.

For example:

> Available text: “The cat sat on the”  
> Possible next token: “mat”

The model uses the available text to predict the next token. It then includes that token when predicting the following one.

During training, the full sentence may already be available. The causal mask prevents each position from seeing future tokens—including the answer it is learning to predict.

**5. How are these terms related?**

| Term | Main idea | Simple question |
|---|---|---|
| Attention | Weigh relevant information | “Which clues are useful?” |
| Self-attention | Use information from the same text | “Where do the clues come from?” |
| Causal attention | Allow only current and earlier tokens | “Which clues are allowed?” |

**Self-attention and causal attention can work together.**

Self-attention describes **where the information comes from**. Causal attention describes **which positions are allowed**.

Combining them gives **causal self-attention**, used by many text-generating LLMs.

<img src="images/attention_self_attention_causal.png" alt="What causal attention is" width="800">

*At a position, causal attention can use that position and earlier ones. Later positions are hidden.*

### Why word order matters

"The dog chased the cat" and "The cat chased the dog" use the same words and mean opposite things.

So each token also carries **position information**, telling the model where it sits in the sequence.



<img src="images/07_word_order.png" alt="Why word order matters" width="800">

*Position information helps the model distinguish different meanings made from the same words.*


# Transformer Layers, Skip Connections, and Normalization

## 1. What is a layer?

A **Transformer layer is one processing stage inside the model**.

It receives information, performs calculations, and passes updated information to the next layer.

The information is stored as **lists of numbers representing tokens**. A token is a small piece of text, often a word or part of a word.

For example:

> “I deposited money in the bank.”

A layer can update the numbers representing “bank” using information from “money.”

The word itself does not change. Its **numerical representation** changes to include context.

Think of a layer as **one round of updating notes**.

A Transformer contains several layers stacked together. Each layer builds on the previous layer’s work.

## 2. What does each layer do?

A typical Transformer layer contains two main processing parts, supported by skip connections and normalization.

### A. Self-attention: gather useful context

Self-attention combines information from allowed tokens.

In our example, “bank” can receive information from “money.”

In a causal LLM, each token can use only itself and earlier tokens.

**Simple idea:** gather useful clues from the text.

### B. Feed-forward network: process the information

The feed-forward network applies learned calculations to each token’s representation separately.

It works with the contextual information that attention has already gathered.

**Simple idea:** process the clues to produce an updated representation.

### C. Skip connections: add updates to the existing information

Skip connections add the input of a processing part back to its output.

We will explain this below.

### D. Normalization: adjust numerical scales

Normalization helps keep the numerical representations on manageable scales.

We will explain this below too.

### Do different layers have fixed jobs?

Usually, the layers share the same basic design but have **different learned weights**.

They are not manually assigned jobs such as:

- Layer 1: learn words.
- Layer 2: learn grammar.
- Layer 3: learn meaning.

Their roles develop during training and can overlap.

**One layer does not generate one word.** The stack of layers processes information before the model predicts the next token.

## 3. What is a skip connection?

A **skip connection**, also called a **residual connection**, provides a direct path around a processing part.

The model adds the original input to the result of that processing part:

**Result = input + calculated update**

For example, imagine these simplified numbers:

- Input: `[2, 4]`
- Calculated update: `[1, -1]`
- Result after addition: `[3, 3]`

The numbers are added position by position.

### What does it do?

- Gives existing information a direct path through the network.
- Lets a processing part learn an update to its input.
- Helps training signals, called **gradients**, travel through many layers.

This makes deep models easier to train.

**Analogy:** start with your existing notes and add revisions, instead of rewriting everything from scratch.

The model literally adds numbers; it does not keep a separate, untouched copy of the notes in the result.

## 4. What is normalization?

**Normalization adjusts the scale of the numbers representing a token.**

As information passes through many layers, numerical scales can vary. Normalization makes those scales more controlled.

Common methods include:

- **LayerNorm:** adjusts the numbers using their mean and variation.
- **RMSNorm:** adjusts their overall magnitude without subtracting their mean.

These methods also use learned scaling parameters.

You do not need the formulas to understand their purpose.

### What does it do?

- Helps control the scale of numerical representations.
- Makes calculations during training more stable.
- Helps many layers work together effectively.

Normalization does **not** make every number equal or necessarily put every number between 0 and 1.

**Analogy:** adjust the overall volume of a recording while keeping the differences between its sounds.

## 5. Quick comparison

| Component | Main job | Simple analogy |
|---|---|---|
| Transformer layer | Perform one stage of processing | One round of revising notes |
| Self-attention | Combine information from allowed tokens | Gather useful clues |
| Feed-forward network | Transform each token’s information | Work with the clues |
| Skip connection | Add the input back to the calculated update | Keep the starting notes and add revisions |
| Normalization | Control numerical scales | Adjust the volume |

The exact order of these operations varies between Transformer designs.

<img src="images/transformer_layers_simple.png" alt="What a layer is" width="800">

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



<img src="images/09_next_token_probabilities.png" alt="What next-token prediction is" width="800">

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



<img src="images/10_flowchart.png" alt="How generation works" width="500">

*Generation is a loop: predict, pick, append, and check whether to stop.*

### What a base model is

A **base model** has been trained to predict text, and nothing else.

It has never been taught that a question deserves an answer.

Ask one to "Explain gravity" and it may explain it, or repeat your words back, or carry on as though writing a textbook. A good answer is possible. It is not guaranteed.

> That is what you saw on Day 1. The model was not broken.



<img src="images/11_flowchart.png" alt="What a base model is" width="800">

*A base model predicts a continuation. It has not necessarily been trained to follow your request as an assistant.*

### Generating is not training

Generating text uses the parameters the model already has. It does not change them.

Nothing you type is learned.

For example, tell the model your name in one request and it has no idea who you are in the next one.

> **Remember:** A base model predicts continuations. It does not automatically behave like a chat assistant.


<img src="images/12_flowchart.png" alt="Generating is not training" width="800">

*In this notebook, generating text does not update model weights. A prompt can affect the current output without becoming training.*


---

## 3. Using the tokenizer to encode and decode text

### What a token is

A **token** is a small piece of text — a whole word, part of a word, punctuation, or whitespace.

Models read and write tokens, never words. **One word does not mean one token.**

Common words are usually one token. Rare and technical words get split into several.

For example, you would expect "the" and "hospital" to be one token each, while "pneumonoultramicroscopic" becomes several pieces. Your script prints the real counts.



<img src="images/13_token_pieces.png" alt="What a token is" width="800">

*Tokens are not the same as words. The actual split depends on the tokenizer.*

### What a tokenizer is

A **tokenizer** is the tool that cuts text into tokens and converts them to IDs, and back again.

Every model has its own. The same sentence gives different tokens on different models.

For example, one sentence may come to 9 tokens on our model and 12 on another. Neither is wrong; they use different vocabularies.



<img src="images/14_flowchart.png" alt="What a tokenizer is" width="600">

*The tokenizer translates between readable text and IDs. This split and these IDs are made up.*

### What a vocabulary is

A **vocabulary** is the full list of tokens a tokenizer knows, each with its ID.

Ours holds roughly 150,000 entries.

For example, if the token `" fun"` sits at position 309 in that list, then 309 is its ID.



<img src="images/15_vocabulary_table.png" alt="What a vocabulary is" width="800">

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



<img src="images/16_encoding.png" alt="Encoding" width="800">

*Encoding produces token IDs. Count the IDs to get the token count; the example split is illustrative.*

### Decoding

**Decoding** turns token IDs back into readable text. It is how generated tokens become an answer a person can read.

Decode the **whole** sequence, not single pieces. Some pieces only make sense joined together.

For example, a long word may arrive as `"Learn"` and `"ing"`. Each piece on its own looks odd. Joined, you get "Learning".

Decoding settings can hide special tokens or change spacing, so check those settings when something looks wrong.



<img src="images/17_flowchart.png" alt="Decoding" width="800">

*Decode the full sequence to recover readable text. Individual pieces can look strange on their own.*

### Why the matching tokenizer matters

The model learned its IDs from one specific tokenizer.

Use a different one and the same text gets different IDs. The model is then reading nonsense.

For example, ID 309 might mean `" fun"` in one tokenizer and `" hospital"` in another. The model cannot tell. It just follows the number it is given.

Always use the tokenizer that belongs to your exact model, and record its **revision** — the identifier of the saved version you used.



<img src="images/18_flowchart.png" alt="Why the matching tokenizer matters" width="800">

*Use the tokenizer saved with the model. This imaginary ID collision shows why matching matters.*

### What to look at

For each piece of text, inspect the original text, the token pieces, the IDs, the token count, and the decoded result.

Compare a plain sentence against text with punctuation, numbers, or unusual words.

**Count the real IDs. Do not estimate from the number of words.**

> **Remember:** Encoding turns text into IDs. Decoding turns IDs back into text. Token counts depend on the tokenizer.


<img src="images/19_flowchart.png" alt="What to look at" width="800">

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



<img src="images/20_flowchart.png" alt="The rule to plan with" width="800">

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



<img src="images/21_budget_window.png" alt="Worked example" width="800">

*2,048 − 1,800 = 248. Asking for 400 new tokens exceeds the available room.*

### Sequence length is not context length

If your input is 120 tokens, its sequence length is 120 — even if the model could handle 32,000.

One is what you actually have. The other is the maximum allowed.

> On **Day 3** we cut text into fixed-length sequences, and on **Day 4** the sequence length is a setting we choose. We pick a small one, because longer sequences cost far more memory to train on.



<img src="images/22_sequence_capacity.png" alt="Sequence length is not context length" width="800">

*Sequence length is current usage; context length is capacity. These example counts are illustrative.*

### What truncation is

**Truncation** means cutting a sequence down to fit a limit.

It happens silently. There is no error. If the important part of your prompt was at the end, it is simply gone — and the model answers confidently without it.

For example, paste a long document and put your question at the very end. The end is what gets cut, so the question disappears and the model answers the document instead.

Check what survived. Do not assume all your text was processed.

> **Remember:** Budget the input and the answer together, including special tokens.


<img src="images/23_truncation.png" alt="What truncation is" width="800">

*When truncation is enabled, some tokens are removed. Which end is cut depends on the settings; inspect the remaining text.*


---

## 5. Special Tokens: EOS and PAD

**Special tokens are markers with specific jobs.** They help the system organize and process text.

Two common examples are **EOS** and **PAD**.

## 1. What is EOS?

**EOS** stands for **End of Sequence**.

It marks the end of a sequence of tokens, such as a completed response.

Example:

> Hello there <EOS>

Think of EOS as a sign saying:

> “This sequence is finished.”

### What does EOS do?

- During training, it can teach the model where a sequence should end.
- During generation, producing an EOS token can tell the system to stop generating.

**EOS is not the same as a full stop.** A response can contain many sentences and full stops before it ends.

## 2. What is PAD?

**PAD** stands for **Padding**.

It fills extra positions so sequences of different lengths can be processed together in a rectangular batch.

A **batch** is a group of examples processed together.

Imagine these two sequences:

- “Hi”
- “I like to read books”

The first is shorter. Padding can make both occupy the same number of slots.

For this simplified example, treat each word as one token:

| Sequence | Slot 1 | Slot 2 | Slot 3 | Slot 4 | Slot 5 | Slot 6 |
|---|---|---|---|---|---|---|
| Short | Hi | <EOS> | <PAD> | <PAD> | <PAD> | <PAD> |
| Longer | I | like | to | read | books | <EOS> |

Both rows now have **six slots**.

### What does PAD do?

- Makes sequence lengths match when batching requires it.
- Allows efficient processing of multiple examples together.
- Fills unused space without adding meaningful text.

Think of PAD as **empty seats added to complete a row**.

Padding positions are normally excluded using an **attention mask**, so real tokens do not use them as context. Padding targets are also normally excluded from the training loss—the score used to measure prediction errors.

PAD is not an ordinary space character.

## 3. How are EOS and PAD different?

| Feature | EOS | PAD |
|---|---|---|
| Full name | End of Sequence | Padding |
| Main purpose | Mark the end of a sequence | Fill unused positions |
| Simple meaning | “Finished.” | “Extra slot.” |
| Normally learned as a prediction target? | Yes, where an ending is expected | No; padding targets are normally ignored |
| Signals generation to stop? | Yes, when configured as a stopping token | Not because of its padding role |

**EOS marks an ending. PAD fills unused space.**

## 4. Do all models use these exact markers?

No. `<EOS>` and `<PAD>` are readable labels used here for explanation.

Actual spellings and token IDs vary. Some systems reuse the EOS token ID for padding, but the two roles remain different; masks identify which positions are padding.

Padding can appear on the left or right, depending on the system. The diagram shows right padding.



<img src="images/eos_pad_simple.png" alt="What special tokens are" width="800">

*Special tokens have IDs too. The actual markers and automatic insertion rules depend on the tokenizer.*



### What padding is

A **batch** is a group of sequences processed together. They must all be the same length to go in together.

For example, a batch of 8 prompts is processed in one pass instead of eight separate ones, which is far faster.

So if one sequence has 5 tokens and another has 3, the shorter one gets 2 **padding** tokens.

Padding is filler. It is not content.



<img src="images/26_padding.png" alt="What padding is" width="800">

*Padding fills unused positions so these two sequences can be processed in a rectangular batch.*

### What an attention mask is

An **attention mask** tells the model which positions are real tokens and which are padding.

`1` means a real token. `0` means padding.

A 3-token sequence padded to 5 positions, with padding on the right:



Without the mask, the model would try to learn from filler.

Padding can go on either side. Follow the settings you are given.

EOS and PAD do different jobs, even when a setup reuses the same ID for both.



<img src="images/27_attention_mask.png" alt="What an attention mask is" width="800">

*The padding mask identifies filler positions. Causal attention adds a separate rule that hides future positions.*

### What to inspect

- Which special tokens exist, and their IDs.
- Whether encoding adds any of them automatically.
- Which token stops generation.
- Which token marks document endings, and which is padding.
- Whether decoding shows or hides them.

> **Remember:** End markers mark boundaries. Padding fills space. The mask tells them apart.


<img src="images/28_flowchart.png" alt="What to inspect" width="800">

*Read the actual settings instead of assuming that every tokenizer handles special tokens the same way.*


---

## 6. Temperature, top-p, and output-length limits

The model gives you probabilities. **Generation settings** decide how a token gets picked from them, and when to stop.

None of these settings retrain the model. They only change how its existing output is used.

### What greedy decoding is

**Greedy** means taking the highest-probability token, every step.

Same prompt, same answer, every time.

For example, ask "The capital of France is" ten times and you get "Paris" ten times.



<img src="images/29_flowchart.png" alt="What greedy decoding is" width="600">

*Greedy decoding always chooses a highest-probability candidate at each step. The most likely token is not necessarily factually correct.*

### What sampling is

**Sampling** means picking a token at random, according to the probabilities.

More varied. Not repeatable, unless you fix the random **seed**.

For example, ask the same question three times and you may get three different wordings of the same answer.

A **seed** is the starting number for that randomness. Fix the seed at 42 and the same run gives the same answer again, which is what makes a sampled result reproducible.



<img src="images/30_flowchart.png" alt="What sampling is" width="800">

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



<img src="images/31_temperature.png" alt="What temperature is" width="800">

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



<img src="images/32_top_p.png" alt="What top-p is" width="800">

*Keep the smallest leading set that reaches the threshold. Top-p controls probability mass, not a fixed number of tokens.*

### What an output-length limit is

A **maximum new tokens** limit caps how much the model may generate after your input.

It is a ceiling, not a target. The model may stop earlier by producing an end token. If it hits the ceiling first, it stops mid-sentence.

For example, ask for an explanation with a limit of 20 tokens and you get something like "Photosynthesis is the process by which plants convert light energy into chemical" — cut off, with no full stop.

Check *which* limit you are setting. A **new-token limit** counts only generated tokens. A **total-length limit** counts input and output together.



<img src="images/33_flowchart.png" alt="What an output-length limit is" width="800">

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


<img src="images/34_flowchart.png" alt="Comparing two settings" width="800">

*Change only temperature. One comparison shows what happened in those runs; it does not prove that one setting is always better.*


---

## 7. CPT on raw text versus SFT on instruction-response examples

Both continue training a model that already exists. Both change its parameters — unlike generation settings, which change nothing.

### What CPT is

**Continued pre-training** carries on with next-token training, using **raw text** — ordinary passages, not arranged as questions and answers.

> Plants use sunlight to make food through photosynthesis. Their leaves absorb light.

The model learns to predict the next token in text like this. That teaches it the words, phrasing and subject matter of one subject.

It does **not** teach it how to answer you.



<img src="images/35_flowchart.png" alt="What CPT is" width="800">

*CPT trains on ordinary subject text. It targets continuation of that text, not specifically question-answer behaviour.*

### What SFT is

**Supervised fine-tuning** trains on **pairs**: an instruction, and the response we want.

> **Instruction:** Explain photosynthesis in one simple sentence.
> **Response:** Photosynthesis is how plants use sunlight to make food.

The instruction sets the situation. The response shows the behaviour we want.

The model is still predicting tokens. But now the examples push it toward answering properly.



<img src="images/36_flowchart.png" alt="What SFT is" width="800">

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



<img src="images/37_cpt_vs_sft.png" alt="Side by side" width="800">

*Both use token prediction, but their training examples and intended outcomes differ.*

### Why in that order

We do CPT first, evaluate it, then choose what to start SFT from.

Predicting subject text better and following instructions better are two different outcomes. Neither one causes the other.

> **Remember:** CPT uses subject text. SFT uses instructions with the responses we want.


<img src="images/38_flowchart.png" alt="Why in that order" width="800">

*CPT is evaluated before choosing the SFT starting point. Better subject prediction does not automatically mean better instruction following.*


---


