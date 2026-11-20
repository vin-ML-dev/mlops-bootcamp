# Day 1 — Start Your Project

### LLMOps / MLOps: Build, Train and Productionize Your Model

**By the end of today:** a language model answers a question on your computer, and that answer is saved in your own GitHub repository.

---

## What Today Covers

1. What MLOps and LLMOps mean, and what the model lifecycle is
2. The AI assistant service we will build, and its parts
3. Python setup, a GitHub account, and the basic Git commands
4. Running the model with the starter code
5. Writing down the model version and its first answers

---

## What You Need

- Python 3.10, 3.11 or 3.12
- A terminal (PowerShell on Windows, Terminal on Mac or Linux)
- Internet, and about 6 GB of free disk space

No machine learning background. No GPU.

---

# Part 1 — MLOps, LLMOps and the Model Lifecycle

---

## A Story

A student builds a model in a notebook.

It works. They show the teacher. Everyone claps.

Now **10,000 people** want to use it.

Every day. Without it breaking.

---

## That Gap Is MLOps

> **MLOps** = taking a model from a notebook
> to a service real people can use,
> and **keeping it working**.

The model is the small part.

Everything around it is the job.

---

## Why It Needs Its Own Name

Normal software has **one** thing that changes: **code**.

Machine learning has **three**:

| Part | Changes when... |
|---|---|
| **Code** | A developer edits a file |
| **Data** | The world changes |
| **Model** | You train it again |

---

## And That Causes a Real Problem

Imagine your service starts giving worse answers next month.

**Was it the code? The data? The model?**

If you cannot answer that, you cannot fix it.

> So MLOps keeps track of all three, together,
> and writes down which version of each produced which result.

That is why we will write things down constantly in this course.

---

## What Is LLMOps?

**LLMOps** is MLOps for **large language models** — models that read and write text.

Same ideas. A few things are harder.

---

## What Makes a Language Model Harder

| A classical model | A large language model |
|---|---|
| A few megabytes | **Gigabytes** — too big for Git |
| Input is numbers in a table | Input is any text you like |
| Output is one number or label | Output is many words |
| Right or wrong is obvious | "Is this a good answer?" is a judgement |
| Answers in milliseconds | Answers in seconds, and costs more |
| Trained from nothing | Built by adapting someone else's model |

Each of these gets its own day later in the course.

---

## The Model Lifecycle

These are the stages a model passes through. The course follows this loop.

```
      ┌──────────────────────────────────────────────┐
      ▼                                              │
  1. DATA ──► 2. TRAIN ──► 3. EVALUATE ──► 4. PACKAGE│
  collect      teach the    is it good     make it   │
  clean        model          enough?      ready to  │
  split                           │        run       │
                           no ────┘            │     │
                                               ▼     │
                                         5. SERVE    │
                                      let users ask  │
                                        questions    │
                                               │     │
                                               ▼     │
                                         6. DEPLOY   │
                                      put it on real │
                                         machines    │
                                               │     │
                                               ▼     │
                                        7. MONITOR   │
                                       watch it and  │
                                       measure it    │
                                               │     │
                                               └─────┘
                                      something changed
                                       → go round again
```

---

## Where Our 40 Days Sit on the Loop

| Stage | Days |
|---|---|
| Basics first | **1–5** |
| 1. Data | 6 |
| 2. Train | 7 |
| 3. Evaluate | 8 |
| 4. Package | 9–10 |
| 5. Serve | 11–16 |
| 6. Deploy | 17–30 |
| 7. Monitor | 31–34 |
| Updating, undoing, fixing failures | 35–37 |
| Proving it all works | 38–40 |

---

## The Loop Never Ends

A model is **not** "finished".

A model is **"currently deployed"**.

---

# Part 2 — The AI Assistant Service

---

## One Project. Eight Weeks.

You send a question over the internet.

The service sends back an answer, written by a small language model **you trained yourself**.

Every day adds one piece to the same project. Nothing is thrown away.

---

## Its Parts

The names will mean nothing yet. Each one gets its own day.

```
                   ┌────────────────────────────────────┐
  Your question ──►│  The gateway          (Days 11–16) │
                   │  • is this request sensible?       │
                   │  • are you allowed in?             │
                   │  • are you asking too often?       │
                   │  • did we answer this before?      │
                   └─────┬────────────────────┬─────────┘
                         │                    │
                         ▼                    ▼
              ┌──────────────────┐  ┌────────────────────┐
              │ Redis   (Day 14) │  │ Model server       │
              │ • saved answers  │  │           (Day 10) │
              │ • request counts │  │ • loads our model  │
              └──────────────────┘  │ • writes the answer│
                                    └─────────┬──────────┘
                                              │
                                   ┌──────────▼──────────┐
                                   │  Our own model      │
                                   │  Qwen3-1.7B-Base,   │
                                   │  trained by us      │
                                   │           (Days 6–9)│
                                   └─────────────────────┘

  Packed up with:  Docker (17–18) → Kubernetes (21–25) → automation (26–30)
  Watched by:      dashboards and alerts (31–33)
```

---

## Why Each Part Is There

| Part | Why it exists |
|---|---|
| **FastAPI** (the gateway) | Something must receive your question |
| **Pydantic** | Throws out nonsense requests before they reach the model |
| **API key** | So not everyone on the internet can use your computer for free |
| **Redis** | The same question twice should not cost two answers |
| **Request limits** | One user must not be able to take the whole service down |
| **llama.cpp** (model server) | Runs the model on a normal CPU, so it works on any laptop |
| **Docker** | Turns "it works on my machine" into "it works everywhere" |
| **Kubernetes** | Restarts what crashes, adds copies when busy |
| **GitHub Actions** | Runs your tests automatically, so broken code never ships |
| **Argo CD** | Makes Git the single source of truth for what is running |
| **Dashboards and alerts** | You cannot fix what you cannot see |

---

## Our Model

# Qwen3-1.7B-Base

**Small** — it fits on a free online GPU, and runs on an ordinary CPU once we shrink it.

**Base** — it has learned exactly one skill: **guess the next word**.

Nobody has taught it to answer questions, follow instructions, or stop talking.

---

## ⚠️ Before You Run It

The model will **ramble**.

It will **ignore** what you asked.

It may **not stop**.

---

## That Is Not a Bug

### That is the point.

Today is the **"before"** picture.

**Day 7** we teach it to behave.
**Day 8** we prove we improved it.

> If your output looks strange, you did it right.
> There is nothing to debug.

---

# Part 3 — Python Setup

---

## Check Python

```bash
python --version
```

You need **3.10, 3.11 or 3.12**.

Nothing happens? Try `python3`, or `py` on Windows.

---

## Make the Project Folder

```bash
mkdir ai-assistant-service
cd ai-assistant-service
```

This folder is your project for the next 8 weeks.

---

## Make a Virtual Environment

```bash
python -m venv .venv
```

Switch it on:

```bash
source .venv/bin/activate      # Mac / Linux
.venv\Scripts\activate         # Windows
```

---

## What a Virtual Environment Is

> A **private box of libraries** used only by this project.

Without one, two projects that need different versions of the same library fight, and one of them breaks.

With one, each project has its own copies.

---

## ✋ Check Before Going Further

Look at the start of your terminal line.

Do you see **`(.venv)`** ?

**If not, stop and switch it on again.** Nothing else today will work.

---

## Install the Libraries

```bash
pip install -r requirements.txt
```

About 2 GB, so give it a few minutes.

---

## Why the File Says `==`

Inside `requirements.txt`:

```
transformers==4.57.1
```

The `==` means "exactly this version".

Without it, two students install on different days, get different versions, get different results — and then cannot compare anything.

---

## Check Your Setup

```bash
python check_setup.py
```

Wait for OK on every line.

---

# Part 4 — GitHub and Git

---

## Git and GitHub Are Two Different Things

**Git** is a tool **on your computer**.
It remembers every version of your files, so you can always go back.

**GitHub** is a **website**.
It keeps a copy of that history online, so you cannot lose it, and other people can see your work.

Similar names. That is the only confusing part.

---

## Create Your GitHub Account

1. Go to **github.com** → Sign up
2. **Choose your username carefully**
3. Verify your email
4. Create a new repository called **`ai-assistant-service`**
5. **Do not** tick "Add a README"

> This repository is your portfolio for the next 8 weeks.

---

## Tell Git Who You Are

Run this once ever, not once per project.

```bash
git config --global user.name  "Your Name"
git config --global user.email "your@email.com"
git config --global init.defaultBranch main
```

---

## The Basic Git Commands

| Command | What it means |
|---|---|
| `git init` | Start tracking this folder |
| `git status` | What has changed since my last save? |
| `git add .` | Put my changes in the box |
| `git commit -m "msg"` | Seal the box and write a label on it |
| `git log --oneline` | Show the list of boxes so far |
| `git push` | Send my boxes to GitHub |
| `git pull` | Get boxes from GitHub |
| `git diff` | Show exactly which lines changed |

---

## Remember It Like This

**`add`** → put it in the box

**`commit`** → seal it and label it

**`push`** → ship it to GitHub

Three steps, every class, for 8 weeks.

---

## `.gitignore`

This file lists everything Git should **pretend does not exist**.

Git is for **small text files that humans write**.

Git is **not** a storage drive.

---

## What Must Never Go Into Git

| Never commit | Why not |
|---|---|
| `.venv/` | Thousands of files, and anyone can rebuild it from `requirements.txt` |
| Model files (`.safetensors`, `.gguf`) | **Gigabytes.** GitHub refuses files over 100 MB |
| `.env`, keys, passwords | A leaked key is a real security incident |

> **Code and settings go in Git.**
> **Model files and secrets stay out of Git.**

This rule holds for all 8 weeks.

---

# Part 5 — Writing Down the Model Version

---

## A Model Name Is Not Enough

Saying "Qwen3-1.7B-Base"

is like saying

**"a Toyota"**.

Which one? From when?

---

## Because Models Get Updated

The files behind a model name can change.

What you download **today** may differ from what someone downloads **next month**, under the same name.

---

## A Revision Points at One Exact Version

A **revision** is a long code:

```
d3e1f2a9c4b...
```

Same revision → same files → same behaviour. Always.

Our script looks this up and saves it for you.

---

## So We Save All of This Together

| What we save | Why we need it |
|---|---|
| The model name | Which model |
| **The revision** | Which exact version of it |
| The settings | Same question + different settings = different answer |
| The questions | So a later comparison is fair |
| The answers | This is the "before" picture |

---

## Why It Matters Today

On **Day 8** you compare this base model with your own trained model.

That comparison is **worthless** unless today's run was written down properly.

> Today it feels like paperwork.
> On Day 8 it becomes your proof.

---

# Part 6 — Hands-On

**Create the project repository, run the starter model, and save a few baseline responses.**

---

## Step 1 — Get the Starter Code

Put the Day 1 starter files into your `ai-assistant-service` folder:

```
README.md         requirements.txt    .gitignore
check_setup.py    run_model.py        OBSERVATIONS.md
```

Six files. That is the whole project, for now.

---

## Step 2 — Set Up and Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python check_setup.py
```

---

## Step 3 — Run the Model

```bash
python run_model.py
```

The first run downloads the model, so it takes a few minutes.

---

## What the Script Does

Open `run_model.py` and read it. It is short, with comments, and has four steps:

1. **Looks up the exact revision** of the model
2. **Loads the model**
3. **Asks the four questions** listed near the top of the file
4. **Saves** the answers to `outputs/baseline_responses.json`
   and an easy-to-read copy to `outputs/baseline_summary.md`

Read the four questions now, so you know what to expect.

---

## If Your Computer Cannot Download the Model

Open `run_model.py` and change one line near the top:

```python
DRY_RUN = True
```

Run it again. It writes fake answers instead, so you can still finish and commit.

Set it back to `False` and run it properly at home.

---

## Step 4 — Read What the Model Wrote

Open `outputs/baseline_summary.md`.

Read the answers properly. Do not skim.

---

## Ask Yourself Four Things

**1.** Did it **answer** the question, or just carry on writing text?

**2.** Did it **stop** by itself, or keep going until it ran out of room?

**3.** Did it **repeat** itself?

**4.** When asked for "one word" or "a numbered list", did it obey?

---

## Step 5 — Write Down What You Saw

Open `OBSERVATIONS.md` and fill in the table.

> This is the evidence you use on **Day 8**.
> Without it, "my trained model is better" is just a feeling.

---

# Part 7 — Commit and Push

**Commit the starter code, README, dependencies, .gitignore and sample responses — with no model weights and no credentials.**

---

## Step 1 — Put Your Work in the Box

```bash
git init
git add .
git status
```

---

## ✋ STOP. Actually Read `git status`.

Check the list. You should **not** see:

**No** `.venv/`

**No** `.env`

**No** `.safetensors` or any other model file

> Checking this before every commit prevents the most common
> beginner accident: leaking a password, or trying to upload
> gigabytes of model files.

---

## Step 2 — Seal It and Send It

```bash
git commit -m "Day 1: project setup and first answers from Qwen3-1.7B-Base"
git branch -M main
git remote add origin https://github.com/<your-username>/ai-assistant-service.git
git push -u origin main
```

---


