# Day 1: Start Your Project

## Today's Topics

1. What is this course project about?
2. What is MLOps?
3. What is LLMOps?
4. The MLOps lifecycle
5. The AI Assistant Service and its components
6. Python setup, GitHub account, and basic Git commands
7. Running the starter model (Qwen3-1.7B-Base)
8. Recording the model revision and first responses
9. Important terms

---

## 1. What Is This Course Project About?

In this course, we will build **one project from start to end**:

> **AI Assistant Service**: we start with a base model and finish with a deployed, monitored application.

In simple words, we will:

1. **Take** a small AI language model (Qwen3-1.7B-Base).
2. **Train** it a little more so it follows instructions better. This is called fine-tuning.
3. **Serve** it, so other programs can send it questions and get answers.
4. **Wrap** it in an API, so users can talk to it over the internet.
5. **Package** it with Docker and **run** it on Kubernetes.
6. **Watch** it with monitoring tools to check that it stays healthy and gives good answers.

**How we will learn:**
- We start building the project **today, in the first class**.
- We learn each new concept **only when the next project step needs it**.
- Every class ends with a working change, which we **commit and push to GitHub**.
- At the end, you will have a complete **GitHub portfolio** that shows your work.

---

## 2. What Is MLOps?

**MLOps (Machine Learning Operations)** is the practice of deploying, monitoring, and maintaining machine learning models so they work reliably in real applications.

---

## 3. What Is LLMOps?

**LLMOps (Large Language Model Operations)** is similar, but focuses on large language models, like those powering chatbots. It also involves managing prompts, checking response quality, and controlling costs.

---

## 4. The MLOps Lifecycle

The **MLOps lifecycle** is the process of building, deploying, and continuously improving a machine learning model.

```
 1. Define the problem ──► 2. Collect & prepare data ──► 3. Train the model
          ▲                                                      │
          │                                                      ▼
 7. Retrain & improve ◄── 6. Monitor the model ◄── 5. Deploy ◄── 4. Evaluate
```

1. **Define the problem:** Decide what the model should predict or solve.
2. **Collect and prepare data:** Gather, clean, and organize the data.
3. **Train the model:** Teach the model using the prepared data.
4. **Evaluate the model:** Check its performance on unseen data.
5. **Deploy the model:** Make it available in a real application.
6. **Monitor the model:** Track prediction quality, speed, and changes in data.
7. **Retrain and improve:** Update the model with new data, evaluate it, and deploy again.

It's a **continuous cycle** because data and real-world needs change over time.

---

## 5. The AI Assistant Service and Its Components

Here is the full system we will build over the course:

```
   User
    │  sends a question
    ▼
┌──────────────┐     ┌─────────┐
│  FastAPI     │◄───►│  Redis  │  (cache + request limits)
│  (our API)   │     └─────────┘
└──────┬───────┘
       │ asks the model
       ▼
┌──────────────┐
│  llama.cpp   │  (runs the model)
│  + our model │
└──────────────┘

All of this runs in Docker containers on Kubernetes,
and is watched by Prometheus + Grafana (monitoring).
```

| Component | What it does (simple words) |
|---|---|
| **Model (Qwen3-1.7B-Base)** | The "brain" that reads a question and writes an answer |
| **llama.cpp** | A program that runs the model and answers requests |
| **FastAPI** | Our API. It receives user requests and sends back answers |
| **Redis** | Fast memory storage. It saves repeated answers (caching) and limits how many requests a user can send |
| **Docker** | Packs our app into a "box" (container) so it runs the same everywhere |
| **Kubernetes** | Runs and manages many containers. It restarts them if they crash |
| **GitHub Actions / Argo CD** | Automatically check, build, and deploy our code |
| **Prometheus / Grafana** | Collect numbers about the app and show them on dashboards |

Don't worry, we will learn each of these **step by step** in later classes. Today we only need to know the big picture.

---

## 6. Python Setup, GitHub, and Basic Git Commands

### 6.1 Python Setup

We need Python installed. Check it:

```bash
python --version
```

**Virtual environment:** a separate, private folder of Python packages for one project, so it does not mix with other projects.

```bash
python -m venv venv                # create a virtual environment
source venv/bin/activate           # activate it (Mac/Linux)
venv\Scripts\activate              # activate it (Windows)
pip install -r requirements.txt    # install the project packages
```

- **`requirements.txt`**: a file that lists all packages the project needs.

### 6.2 What Are Git and GitHub?

- **Git:** a tool that saves the **history** of your code. You can go back to any old version.
- **GitHub:** a website that stores your Git projects **online**, so you can share them and keep a backup.

> Git = the tool on your computer. GitHub = the online home for your code.

**Create a GitHub account:** go to [github.com](https://github.com) and sign up.

### 6.3 Basic Git Commands

| Command | What it does |
|---|---|
| `git init` | Start tracking a folder with Git |
| `git clone <url>` | Download a project from GitHub |
| `git status` | Show which files have changed |
| `git add <file>` | Choose files to save in the next commit |
| `git add .` | Choose all changed files |
| `git commit -m "message"` | Save a snapshot with a short message |
| `git push` | Upload your commits to GitHub |
| `git pull` | Download the latest changes from GitHub |
| `git log` | Show the commit history |

**Everyday flow:**

```bash
git status
git add .
git commit -m "Add starter code and sample responses"
git push
```

### 6.4 The `.gitignore` File

`.gitignore` tells Git **which files NOT to upload**.

We must **never** push:
- **Model weights** (very large files, often many GB)
- **Credentials** (passwords, API keys, tokens)
- The virtual environment folder (`venv/`)

Example `.gitignore`:

```
venv/
.env
*.gguf
*.safetensors
*.bin
models/
__pycache__/
```

### 6.5 The `README.md` File

`README.md` is the **front page** of your project on GitHub. It explains:
- what the project is
- how to set it up
- how to run it

---

## 7. Running the Starter Model

### About Our Model: Qwen3-1.7B-Base

- **Qwen3:** a family of open LLMs.
- **1.7B:** 1.7 billion **parameters**. Parameters are the numbers the model has learned. More parameters usually means a bigger and more capable model. 1.7B is considered **small** for an LLM, which is good for learning.
- **Base:** a **base model** has only learned to **continue text**. It has **not** been trained to follow instructions or chat yet.

> So if you ask a base model a question, it may not answer properly. It may just continue the text in a strange way.
> This is expected! Later in the course, we will **fine-tune** it to follow instructions better.

### Running It

We will use the **supplied starter code** in the prepared environment. The starter code will:
1. Download/load the model and its tokenizer.
2. Send a few sample prompts to the model.
3. Print the model's responses.

---

## 8. Recording the Model Revision and First Responses

### Model Revision

A model on Hugging Face can be updated over time. The **revision** is the exact version ID (like a commit ID) of the model we used.

**Why record it?** So that anyone, including you in the future, can use the **exact same model** and get the same kind of results. This is called **reproducibility**.

### Baseline Responses

**Baseline** = the starting point we compare against later.

We save the model's **first responses** to a few prompts **before** any training. Later, after fine-tuning, we will compare the new answers with these to see if the model improved.

Example of what to save (for example in `sample_responses.json`):

```json
{
  "model": "Qwen/Qwen3-1.7B-Base",
  "revision": "<model revision id>",
  "responses": [
    {
      "prompt": "What is MLOps?",
      "response": "<model output here>"
    }
  ]
}
```

---

## 9. Important Terms

| Term | Simple Meaning |
|---|---|
| **Model** | A program that has learned patterns from data and can make predictions or generate text |
| **Machine Learning (ML)** | Teaching computers to learn from data |
| **LLM** | Large Language Model: an AI model that understands and generates text |
| **MLOps** | The practice of deploying, monitoring, and maintaining ML models so they work reliably in real applications |
| **LLMOps** | Like MLOps, but for LLMs; also manages prompts, response quality, and costs |
| **MLOps Lifecycle** | The continuous process of building, deploying, and improving a model |
| **Base Model** | A model that only continues text and is not trained to follow instructions |
| **Fine-Tuning** | Training an existing model a little more so it becomes better at a specific task |
| **Parameters / Weights** | The learned numbers inside a model |
| **Prompt** | The input text we give to the model |
| **Response** | The text the model gives back |
| **Inference** | Using a trained model to get an answer |
| **Production** | When real users are using the application |
| **Deployment** | Putting the application where users can reach it |
| **Monitoring** | Watching the app's health and performance |
| **Model Revision** | The exact version ID of a model |
| **Baseline** | The starting result that we compare future results against |
| **Reproducibility** | Being able to repeat the same steps and get the same results |
| **Hugging Face** | A website and library for sharing and downloading AI models |
| **Repository (Repo)** | A project folder tracked by Git |
| **Commit** | A saved snapshot of your code |
| **Push** | Uploading commits to GitHub |
| **Dependencies** | Packages your project needs to run (listed in `requirements.txt`) |
| **Credentials** | Secret information such as passwords, tokens, or API keys |

---

## Today's Hands-On

1. Create the project repository on GitHub.
2. Run the starter model in the prepared environment.
3. Save a few baseline responses.

## Today's Git Task

Commit and push:
- ✅ Starter code
- ✅ `README.md`
- ✅ Dependencies (`requirements.txt`)
- ✅ `.gitignore`
- ✅ Sample responses

Do **not** push:
- ❌ Model weights
- ❌ Credentials

---

## Day 1 Summary

- We will build an **AI Assistant Service**, from a base model to a deployed and monitored app.
- **MLOps** = deploying, monitoring, and maintaining ML models so they work reliably in real applications.
- **LLMOps** = the same for Large Language Models, plus managing prompts, response quality, and costs.
- The **MLOps lifecycle**: define problem → prepare data → train → evaluate → deploy → monitor → retrain. It repeats.
- We set up **Python**, **Git**, and **GitHub**.
- We ran our **base model** and saved its **baseline responses** and **revision**.
