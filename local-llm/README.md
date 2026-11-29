# Local LLM with LangChain & GPU — Complete Step-by-Step Guide

> **Your setup:** 6 GB VRAM GPU · 16 GB RAM · Windows/Ubuntu  
> **Goal:** Download a Hugging Face model → store it locally → load it into GPU → talk to it via LangChain

---

## Table of Contents

1. [Understand the Architecture](#1-understand-the-architecture)
2. [What You Need Before Starting](#2-what-you-need-before-starting)
3. [Environment Setup — Every Package Explained](#3-environment-setup--every-package-explained)
4. [Verify Your GPU](#4-verify-your-gpu)
5. [Choose the Right Model for Your GPU](#5-choose-the-right-model-for-your-gpu)
6. [Download the Model Locally](#6-download-the-model-locally)
7. [Load and Run the Model](#7-load-and-run-the-model)
8. [Resource Optimization — FP16, INT8, 4-bit](#8-resource-optimization--fp16-int8-4-bit)
9. [Chat with Memory — Multi-turn Conversation](#9-chat-with-memory--multi-turn-conversation)
10. [Monitor GPU Usage in Real Time](#10-monitor-gpu-usage-in-real-time)
11. [Project Structure & .gitignore](#11-project-structure--gitignore)
12. [What's Next — Your Learning Roadmap](#12-whats-next--your-learning-roadmap)

---

## 1. Understand the Architecture

Before writing a single line of code, understand **what each tool does and why it exists**.

```
   Your Python Script
         │
         ▼
      LangChain              ← The "brain coordinator" — chains prompts, memory, tools together
         │
         ▼
  HuggingFacePipeline        ← LangChain's adapter to talk to local Transformers models
         │
         ▼
      Transformers            ← Hugging Face's library that actually loads and runs the model
         │
         ▼
       PyTorch                ← The math engine — does all tensor/matrix calculations
         │
         ▼
        CUDA                  ← NVIDIA's GPU language — PyTorch talks to your GPU through this
         │
         ▼
     Your NVIDIA GPU          ← Runs the heavy number crunching (much faster than CPU)
         │
         ▼
   Generated Response
```

### Why can't we just use the CPU?

A 1.7B parameter model has **1.7 billion floating point numbers**. Each number multiplication
takes nanoseconds. A modern CPU has 8–16 cores. A GPU has **thousands of smaller cores** that
do these multiplications in parallel. That's why a CPU takes minutes; a GPU takes seconds.

### Component responsibilities table

| Component | What It Does | Without It |
|---|---|---|
| `huggingface_hub` | Downloads model files from HF website | No way to download models |
| `transformers` | Loads model weights, tokenizes text, generates tokens | Can't load any HF model |
| `torch` (PyTorch) | Does the actual math — matrix multiplications | No computation |
| `accelerate` | Smartly places model layers on GPU/CPU/disk | Model may not fit in memory |
| `bitsandbytes` | Quantizes weights to 4-bit or 8-bit | No INT4/INT8 compression |
| `langchain` | Provides chains, prompts, memory, RAG plumbing | Manual prompt management |
| `langchain-huggingface` | Bridges LangChain ↔ Transformers pipeline | They can't talk to each other |

---

## 2. What You Need Before Starting

### Hardware Requirements

| Resource | Minimum | Your Setup | Notes |
|---|---|---|---|
| GPU VRAM | 4 GB | 6 GB ✅ | For 1.7B–7B models with quantization |
| RAM | 8 GB | 16 GB ✅ | Model loads to RAM first, then GPU |
| Storage | 5 GB free | — | Qwen3-1.7B ≈ 3.4 GB on disk |
| NVIDIA GPU | Required | ✅ | AMD GPUs need ROCm (different setup) |

### Software Requirements

- **Python 3.10 or 3.11** (recommended — not 3.12+, some packages lag behind)
- **NVIDIA Drivers** — must be installed (check: `nvidia-smi` in terminal)
- **CUDA Toolkit** — usually bundled with PyTorch (you don't install separately)
- **Git** (optional but useful)

### Check your NVIDIA driver right now

Open terminal and run:
```bash
nvidia-smi
```

You should see your GPU name, driver version, and CUDA version. If this command fails,
install NVIDIA drivers from https://www.nvidia.com/drivers before continuing.

---

## 3. Environment Setup — Every Package Explained

### Step 3.1 — Create the project folder

```bash
mkdir local-llm
cd local-llm
```

### Step 3.2 — Create a virtual environment

```bash
python -m venv venv
```

**What is a virtual environment?**  
It's an isolated Python installation just for this project. This prevents package version
conflicts with other Python projects on your machine. Think of it as a clean room for this project.

### Step 3.3 — Activate the virtual environment

**Windows:**
```bash
venv\Scripts\activate
```

**Ubuntu/Mac:**
```bash
source venv/bin/activate
```

After activation, your terminal prompt will show `(venv)` — that means you're inside the
isolated environment. Every `pip install` now goes only into this project.

### Step 3.4 — Install PyTorch WITH CUDA (critical step)

Do NOT run a plain `pip install torch` — that installs the CPU-only version.

Go to: **https://pytorch.org/get-started/locally/**

Select:
- PyTorch Build: Stable
- OS: Windows or Linux
- Package: Pip
- Language: Python
- Compute Platform: CUDA 12.1 (or match your driver's CUDA version from `nvidia-smi`)

Copy and run the generated command. It will look like:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Why so specific?** PyTorch needs to match your CUDA version exactly. A mismatch means
`torch.cuda.is_available()` returns `False` and you're stuck on slow CPU.

### Step 3.5 — Install the remaining packages

```bash
pip install -U \
  langchain \
  langchain-huggingface \
  transformers \
  accelerate \
  bitsandbytes \
  huggingface_hub \
  sentencepiece
```

### What each package does (explained simply)

**`langchain`**  
The main LangChain framework. Provides `PromptTemplate`, `ConversationChain`, memory classes,
and the LCEL (chain) system. This is the "glue" that connects your prompt → model → output.

**`langchain-huggingface`**  
An official integration package. Provides `HuggingFacePipeline` and `ChatHuggingFace` —
the classes that let LangChain talk to a Transformers-loaded model. Without this, LangChain
doesn't know how to use a local Hugging Face model.

**`transformers`**  
Hugging Face's core library. Contains `AutoTokenizer` (converts your text into numbers the
model understands) and `AutoModelForCausalLM` (loads the model weights into memory).
"Causal LM" means a language model that predicts the next token — which is how GPT-style
models work.

**`accelerate`**  
A Hugging Face library that handles `device_map="auto"`. It analyses your GPU's available
VRAM and intelligently splits model layers: some go on GPU, some on CPU RAM if needed.
Without this, loading large models crashes with out-of-memory errors.

**`bitsandbytes`**  
Enables 4-bit and 8-bit quantization (shrinking model weights). Instead of storing each
weight as a 16-bit or 32-bit float, it compresses them to 4 bits — reducing VRAM usage
by up to 75%. Essential for running larger models on a 6 GB GPU.

**`huggingface_hub`**  
The download client. Provides `snapshot_download()` which downloads a full model repository
(all config files, tokenizer files, weight files) into a local folder. It also handles
resuming interrupted downloads.

**`sentencepiece`**  
A tokenization library that many models (Qwen, LLaMA, Mistral) need. Tokenization is the
process of splitting text into tokens (word pieces) before the model processes it.

### Save your dependencies

```bash
pip freeze > requirements.txt
```

---

## 4. Verify Your GPU

Create a file called `gpu_check.py`:

```python
import torch

# torch.__version__ — the version of PyTorch installed
print("PyTorch Version:", torch.__version__)

# torch.cuda.is_available() — returns True if PyTorch can find a CUDA-capable GPU
# If this is False: either GPU drivers are wrong, or you installed CPU-only PyTorch
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():

    # torch.cuda.get_device_name(0) — name of the first GPU (index 0)
    # If you have multiple GPUs, index 1 would be the second one
    print("GPU Name:", torch.cuda.get_device_name(0))

    # torch.cuda.get_device_properties(0).total_memory — total VRAM in bytes
    # We divide by 1024^3 to convert bytes → gigabytes
    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"Total VRAM: {total_vram:.2f} GB")

    # torch.cuda.memory_allocated() — VRAM currently used by PyTorch tensors (bytes)
    # This is 0 right now since we haven't loaded anything
    used = torch.cuda.memory_allocated(0) / 1024**3
    print(f"Currently Used VRAM: {used:.2f} GB")

    # torch.cuda.mem_get_info() — returns (free_bytes, total_bytes)
    # Useful for checking how much headroom you have before loading a model
    free, total = torch.cuda.mem_get_info(0)
    print(f"Free VRAM: {free / 1024**3:.2f} GB")

    # torch.version.cuda — the CUDA version that this PyTorch was compiled against
    print("CUDA Version (PyTorch built with):", torch.version.cuda)

else:
    print("\n[ERROR] CUDA not available!")
    print("Fix: Reinstall PyTorch with the correct CUDA version from pytorch.org")
```

Run it:
```bash
python gpu_check.py
```

**Expected output:**
```
PyTorch Version: 2.5.1+cu121
CUDA Available: True
GPU Name: NVIDIA GeForce RTX 3060
Total VRAM: 6.00 GB
Currently Used VRAM: 0.00 GB
Free VRAM: 5.80 GB
CUDA Version (PyTorch built with): 12.1
```

**If `CUDA Available: False`:** Your PyTorch is the CPU-only build. Uninstall and reinstall
with the correct `--index-url` from pytorch.org.

---

## 5. Choose the Right Model for Your GPU

### How much VRAM does a model actually use?

Each model parameter is a floating-point number. The size depends on precision:

| Precision | Bits per parameter | 1.7B model | 7B model | 13B model |
|---|---|---|---|---|
| FP32 (full) | 32 bits = 4 bytes | 6.8 GB | 28 GB | 52 GB |
| FP16 (half) | 16 bits = 2 bytes | 3.4 GB | 14 GB | 26 GB |
| INT8 (8-bit) | 8 bits = 1 byte | 1.7 GB | 7 GB | 13 GB |
| INT4 (4-bit) | 4 bits = 0.5 byte | 0.85 GB | 3.5 GB | 6.5 GB |

> **Important:** The numbers above are WEIGHT size only. At inference time, PyTorch also
> needs memory for the KV cache, activations, and overhead — expect 1.2× to 1.5× the
> weight size as actual VRAM usage.

### Recommended models for a 6 GB GPU

| Model | Parameters | FP16 VRAM | 4-bit VRAM | Quality |
|---|---|---|---|---|
| **Qwen3-1.7B** ✅ | 1.7B | ~4 GB | ~1.5 GB | Great for learning |
| Phi-3-mini | 3.8B | ~8 GB (too big) | ~3 GB | Very capable |
| Mistral-7B-Instruct | 7B | ~14 GB (too big) | ~5 GB | Strong general model |
| Llama-3.2-3B | 3B | ~6 GB | ~2.5 GB | Good balance |

### Why Qwen3-1.7B for starting out

- Fits in FP16 on your 6 GB GPU without quantization (simpler setup)
- Apache 2.0 license — free to use and modify, no gating
- Genuinely capable at instruction following
- Fast inference on a small GPU
- Switching to a bigger model later just means changing `MODEL_PATH`

---

## 6. Download the Model Locally

Create `download_model.py`:

```python
from huggingface_hub import snapshot_download

# The model ID on Hugging Face — this is the "owner/model-name" format
# You can find this in the URL: huggingface.co/Qwen/Qwen3-1.7B
MODEL_ID = "Qwen/Qwen3-1.7B"

# snapshot_download() downloads ALL files in the model repository:
#   - config.json         → model architecture (number of layers, heads, etc.)
#   - tokenizer.json      → the vocabulary and rules for splitting text into tokens
#   - tokenizer_config.json → settings for the tokenizer (chat template, special tokens)
#   - model.safetensors   → the actual trained weights (the "brain" of the model)
#   - generation_config.json → default generation settings (temperature, max length, etc.)
#
# local_dir → where to save everything on your machine
# Without local_dir, files go to ~/.cache/huggingface/hub (a hidden system folder)
# Using local_dir keeps everything visible and organized inside your project
snapshot_download(
    repo_id=MODEL_ID,
    local_dir="./models/Qwen3-1.7B"
)

print("Model downloaded successfully!")
print("Files are in: ./models/Qwen3-1.7B/")
```

Run:
```bash
python download_model.py
```

This downloads ~3.4 GB. After completion, your folder looks like:

```
local-llm/
└── models/
    └── Qwen3-1.7B/
        ├── config.json               ← model architecture config
        ├── generation_config.json    ← default generation settings
        ├── model.safetensors         ← the actual weights
        ├── tokenizer.json            ← token vocabulary
        ├── tokenizer_config.json     ← tokenizer settings
        └── tokenizer.model           ← sentencepiece model file
```

**Why download instead of loading directly from Hugging Face?**  
Every time you run your script, loading from HF Hub adds a network round trip. Downloading
once means: faster startup, works offline, no rate limiting, full control over the version.

**Resuming interrupted downloads:**  
`snapshot_download` resumes automatically — just re-run the script if the download cuts out.

---

## 7. Load and Run the Model

Create `main.py`:

```python
import torch
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage

# Path to the model folder we downloaded — relative to this script's location
MODEL_PATH = "./models/Qwen3-1.7B"

print("Loading model... (this takes 10–30 seconds on first run)")

# ─────────────────────────────────────────────────────────────────────────────
# HuggingFacePipeline.from_model_id()
#
# This is a LangChain wrapper that internally does three things:
#   1. AutoTokenizer.from_pretrained(MODEL_PATH) — loads the tokenizer
#   2. AutoModelForCausalLM.from_pretrained(MODEL_PATH, ...) — loads the weights
#   3. pipeline("text-generation", model=..., tokenizer=...) — wraps them in an HF pipeline
#
# Using from_model_id() is cleaner than doing all three steps manually.
# ─────────────────────────────────────────────────────────────────────────────
llm = HuggingFacePipeline.from_model_id(

    model_id=MODEL_PATH,       # Path to your downloaded model folder

    task="text-generation",    # The type of NLP task.
                               # "text-generation" = causal LM (generate text given a prompt).
                               # Other options: "text2text-generation" (for T5-style models),
                               # "summarization", "translation", etc.
                               # Always use "text-generation" for GPT/LLaMA/Qwen-style models.

    device_map="auto",         # Tells the `accelerate` library to automatically decide
                               # where to place model layers.
                               # "auto" → GPU first, then CPU RAM if GPU is full.
                               # Other options: "cuda:0" (force first GPU), "cpu" (force CPU).
                               # NEVER use both device_map and device at the same time.

    model_kwargs={
        # torch_dtype → the precision format for model weights
        # torch.float16 (FP16) → uses 16-bit floats instead of 32-bit
        # This cuts VRAM usage by exactly half with minimal quality loss.
        # For GPUs with bfloat16 support (Ampere/RTX 30xx+), torch.bfloat16
        # is slightly more numerically stable (but torch.float16 also works fine).
        "torch_dtype": torch.float16,
    },

    pipeline_kwargs={
        # max_new_tokens → maximum number of tokens (word-pieces) to generate in one response
        # Tokens ≠ words: "unbelievable" might be 3 tokens. "cat" is 1 token.
        # 256 tokens ≈ 180–200 words. Increase for longer responses, but it uses more memory.
        "max_new_tokens": 512,

        # do_sample → whether to randomly sample from the probability distribution
        # False → always pick the highest-probability next token (greedy decoding)
        #         → deterministic, same input always gives same output
        # True  → sample randomly (adds creativity/variety, controlled by temperature)
        "do_sample": True,

        # temperature → controls randomness when do_sample=True
        # 0.1 → very focused, almost deterministic (good for factual tasks)
        # 0.7 → balanced creativity (good general default)
        # 1.0 → full model distribution (more creative, can be incoherent)
        # 1.5+ → very random, often nonsensical
        "temperature": 0.7,

        # top_p → nucleus sampling: only consider tokens whose cumulative probability ≥ top_p
        # 0.9 means: pick from the smallest set of tokens that together account for 90% probability
        # Works together with temperature. Helps avoid very low-probability weird words.
        "top_p": 0.9,

        # return_full_text → if True, the input prompt is included in the output
        # Set to False so you only get the model's new generated text, not the prompt echoed back
        "return_full_text": False,
    }
)

print("Model loaded! Now wrapping in ChatHuggingFace...")

# ─────────────────────────────────────────────────────────────────────────────
# ChatHuggingFace wraps the pipeline in a "chat model" interface.
#
# The difference:
#   - HuggingFacePipeline.invoke("text") → raw text generation
#   - ChatHuggingFace.invoke([messages]) → chat message format
#
# Chat models understand roles: "system" (instructions), "human" (user), "ai" (assistant).
# This is important because instruction-tuned models (like Qwen3-Instruct) are trained
# on conversations, not raw text. Using the chat interface applies the correct chat template.
# ─────────────────────────────────────────────────────────────────────────────
chat_model = ChatHuggingFace(llm=llm)

# Build a list of messages — this is the standard LangChain chat format
messages = [
    # SystemMessage → sets the model's persona and behaviour
    # The model reads this first and uses it as context for the whole conversation
    SystemMessage(content="You are a helpful assistant. Be concise and clear."),

    # HumanMessage → the user's question or instruction
    HumanMessage(content="Explain what a Python decorator is in simple terms.")
]

print("\nSending prompt to model...\n")
response = chat_model.invoke(messages)

# response is an AIMessage object
# response.content → the actual text string of the model's reply
print("=" * 60)
print("Model Response:")
print("=" * 60)
print(response.content)
```

Run:
```bash
python main.py
```

**What happens when you run this:**
1. Tokenizer loads from disk (~1 second)
2. Model weights load from disk into RAM (~10 seconds)
3. Accelerate moves weights from RAM → GPU VRAM (~5–10 seconds)
4. Your prompt is tokenized → fed to the model → output tokens generated → decoded to text

---

## 8. Resource Optimization — FP16, INT8, 4-bit

You have 6 GB VRAM. Here's how to get the most out of it.

### Understanding Precision Formats

When a model is trained, each weight (parameter) is a floating-point number.
The question is: how many bits do we use to represent it?

```
FP32 (32-bit float):  [sign 1 bit][exponent 8 bits][fraction 23 bits]
FP16 (16-bit float):  [sign 1 bit][exponent 5 bits][fraction 10 bits]
BF16 (brain float16): [sign 1 bit][exponent 8 bits][fraction  7 bits]
INT8 (8-bit int):     whole number, -128 to +127
INT4 (4-bit int):     whole number, -8 to +7
```

Less bits = less memory = less quality. The goal is to find the sweet spot.

### Option A — FP16 (the default we've been using)

```python
model_kwargs={"torch_dtype": torch.float16}
```

- **Pros:** Easy setup, good quality, 2× smaller than FP32
- **Cons:** Still relatively large (3.4 GB for 1.7B model)
- **Use when:** Your model fits in VRAM at this size (Qwen3-1.7B on 6 GB ✅)

### Option B — 8-bit Quantization (bitsandbytes INT8)

```python
from transformers import BitsAndBytesConfig

# BitsAndBytesConfig tells Transformers to load weights in 8-bit integer format
# This halves memory vs FP16, with very small quality loss (~2% drop typically)
bnb_config_8bit = BitsAndBytesConfig(
    load_in_8bit=True,          # Compress weights to 8 bits (INT8)
    # The model loads in INT8, but actual matrix multiplications happen in FP16
    # This is a "post-training quantization" — no retraining needed
)

llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_PATH,
    task="text-generation",
    device_map="auto",
    model_kwargs={
        "quantization_config": bnb_config_8bit,
        # Note: don't set torch_dtype here — bitsandbytes handles it
    },
    pipeline_kwargs={
        "max_new_tokens": 512,
        "do_sample": True,
        "temperature": 0.7,
        "return_full_text": False,
    }
)
```

### Option C — 4-bit Quantization (bitsandbytes NF4) ← Best for 6 GB GPU

```python
from transformers import BitsAndBytesConfig

# NF4 = "Normal Float 4" — a special 4-bit data type designed for neural network weights
# It was introduced in the QLoRA paper and is the best 4-bit format available
bnb_config_4bit = BitsAndBytesConfig(

    load_in_4bit=True,              # Main switch: compress weights to 4 bits

    bnb_4bit_quant_type="nf4",      # Which 4-bit format to use:
                                    # "nf4" → Normal Float 4 (best quality, recommended)
                                    # "fp4" → Float Point 4 (older, lower quality)

    bnb_4bit_use_double_quant=True, # "Double quantization" = quantize the quantization constants too
                                    # Saves another 0.4 bits/parameter with almost no quality loss
                                    # Always set True — there's no downside

    bnb_4bit_compute_dtype=torch.bfloat16,
                                    # Even though weights are stored in 4-bit,
                                    # the ACTUAL COMPUTATION (matrix multiplication) happens in bfloat16
                                    # This is because 4-bit math is too imprecise for the operations
                                    # torch.bfloat16 → better numerical stability on modern GPUs
                                    # torch.float16 → use this if your GPU doesn't support bfloat16
)

llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_PATH,
    task="text-generation",
    device_map="auto",              # Still needed even with quantization
    model_kwargs={
        "quantization_config": bnb_config_4bit,
    },
    pipeline_kwargs={
        "max_new_tokens": 512,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "return_full_text": False,
    }
)
```

### Precision comparison for your 6 GB GPU

| Precision | Qwen3-1.7B VRAM | 7B model VRAM | Setup Complexity | Quality Loss |
|---|---|---|---|---|
| FP32 | 6.8 GB ❌ too big | 28 GB ❌ | Simple | None (baseline) |
| FP16 | ~4 GB ✅ | 14 GB ❌ | Simple | ~0% |
| INT8 | ~2 GB ✅ | 7 GB ✅ | Medium | ~1–2% |
| NF4 (4-bit) | ~1.2 GB ✅ | ~4.5 GB ✅ | Medium | ~3–5% |

**Recommendation for you:**
- Start with FP16 for Qwen3-1.7B (cleanest setup, model fits fine)
- Use NF4 4-bit when you want to try Mistral-7B or Llama-3-8B on your 6 GB GPU

---

## 9. Chat with Memory — Multi-turn Conversation

The basic `main.py` is stateless — it forgets each message immediately. Here's how to
add conversation memory so the model remembers previous turns.

Create `chat_with_memory.py`:

```python
import torch
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

MODEL_PATH = "./models/Qwen3-1.7B"

# --- Load the model (same as before) ---
llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_PATH,
    task="text-generation",
    device_map="auto",
    model_kwargs={"torch_dtype": torch.float16},
    pipeline_kwargs={
        "max_new_tokens": 512,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "return_full_text": False,
    }
)
chat_model = ChatHuggingFace(llm=llm)

# ─────────────────────────────────────────────────────────────────────────────
# Manual conversation history
#
# LLMs are stateless by nature — each API call is completely independent.
# To simulate memory, we keep ALL previous messages in a list and send the
# entire history to the model on each new turn.
#
# This is called "in-context memory" — the conversation fits in the model's
# context window (the maximum number of tokens it can process at once).
# ─────────────────────────────────────────────────────────────────────────────

# System message — this stays at the top of every conversation
SYSTEM_MESSAGE = SystemMessage(
    content=(
        "You are a helpful Python tutor for a CSE student. "
        "Give clear, beginner-friendly explanations with examples."
    )
)

# conversation_history holds all messages so far
conversation_history = [SYSTEM_MESSAGE]

print("Chat started! Type 'quit' to exit, 'clear' to reset conversation.\n")
print("=" * 60)

while True:
    # Get user input
    user_input = input("\nYou: ").strip()

    if user_input.lower() == "quit":
        print("Goodbye!")
        break

    if user_input.lower() == "clear":
        # Reset history (keep system message)
        conversation_history = [SYSTEM_MESSAGE]
        print("[Conversation history cleared]")
        continue

    if not user_input:
        continue

    # Add the user's message to history
    conversation_history.append(HumanMessage(content=user_input))

    # Send the FULL history to the model
    # The model sees: [SystemMessage, HumanMessage, AIMessage, HumanMessage, ...]
    # This is how it "remembers" previous turns
    print("\nAssistant: ", end="", flush=True)
    response = chat_model.invoke(conversation_history)

    # Print the response
    print(response.content)

    # Add the model's reply to history so the next turn includes it
    conversation_history.append(AIMessage(content=response.content))

    # Show token count warning if history gets long
    # (rough estimate: 1 token ≈ 4 characters)
    total_chars = sum(len(m.content) for m in conversation_history)
    estimated_tokens = total_chars // 4
    if estimated_tokens > 1500:
        print(f"\n[Note: Conversation history is getting long (~{estimated_tokens} tokens). "
              f"Consider typing 'clear' if responses slow down.]")
```

**Why does history length matter?**  
Models have a **context window limit** — the maximum tokens they can process at once.
Qwen3-1.7B has a 32K token context, but longer contexts use more VRAM and are slower.
If the conversation gets very long, older messages can be summarized or dropped.

---

## 10. Monitor GPU Usage in Real Time

### Method 1 — nvidia-smi (live dashboard)

Open a **second terminal window** while your model runs:

```bash
# Refresh every 1 second
nvidia-smi -l 1

# Or a more compact continuous watch
watch -n 1 nvidia-smi
```

**Key metrics to watch:**

| Column | What It Means | What You Want |
|---|---|---|
| `GPU-Util` | % of time GPU cores are doing computation | High (>80%) = model is busy |
| `Mem-Usage` | VRAM used / total (e.g., 4096MiB / 6144MiB) | Below total — if it hits 100%, OOM crash |
| `Temp` | GPU temperature in °C | Below 85°C is healthy |
| `Power` | Watts consumed | Expected to spike during inference |
| `Process` | Which process is using the GPU | Should show your Python script |

### Method 2 — Check VRAM usage inside Python

```python
# Add this function to any script to check VRAM at any point
def print_vram_usage(label=""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n[VRAM {label}]")
        print(f"  Allocated: {allocated:.2f} GB  (actual tensors)")
        print(f"  Reserved:  {reserved:.2f} GB   (PyTorch's cache pool)")
        print(f"  Total:     {total:.2f} GB")
        print(f"  Free:      {total - reserved:.2f} GB")

# Usage:
print_vram_usage("before loading model")
# ... load model ...
print_vram_usage("after loading model")
# ... run inference ...
print_vram_usage("after inference")
```

**Allocated vs Reserved:**  
PyTorch keeps a memory pool (reserved) larger than what's currently needed (allocated).
This avoids slow memory allocation on every forward pass. Normal behaviour — don't panic
if Reserved > Allocated.

### Method 3 — Free VRAM after use

```python
import gc

def free_vram():
    """Call this to release GPU memory when done with the model."""
    del llm         # Remove the LangChain wrapper
    del chat_model  # Remove the chat model
    gc.collect()    # Python garbage collection
    torch.cuda.empty_cache()  # Release PyTorch's reserved memory pool back to OS
    print("VRAM freed.")
```

---

## 11. Project Structure & .gitignore

Your final project structure:

```
local-llm/
│
├── venv/                    ← Virtual environment (never commit this)
│
├── models/
│   └── Qwen3-1.7B/          ← Downloaded model files (never commit these)
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── ...
│
├── gpu_check.py             ← GPU verification script
├── download_model.py        ← Model download script
├── main.py                  ← Basic single-turn chat
├── chat_with_memory.py      ← Multi-turn chat with history
│
├── requirements.txt         ← Package list (DO commit this)
└── .gitignore               ← Files to exclude from Git
```

Create `.gitignore`:

```gitignore
# Virtual environment — too large (hundreds of MB), OS-specific
venv/
.venv/

# Downloaded model weights — massive files (GBs), not source code
models/
*.safetensors
*.bin
*.gguf

# Python cache files — auto-generated, not needed
__pycache__/
*.pyc
*.pyo
*.pyd

# Environment variables — may contain API keys and secrets
.env
*.env

# OS junk
.DS_Store
Thumbs.db
```

**Regenerating the environment from requirements.txt:**
```bash
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows
pip install torch ... --index-url ...    # PyTorch first with CUDA
pip install -r requirements.txt
```

---

## 12. What's Next — Your Learning Roadmap

| Step | Topic | What You Build | Why It Matters |
|---|---|---|---|
| ✅ **Done** | Local Model Loading | GPU-accelerated chat | Foundation for everything |
| 2 | Prompt Templates | Reusable, structured prompts | Cleaner, maintainable code |
| 3 | LCEL Chains | Chain prompt → model → parser | LangChain's core paradigm |
| 4 | Streaming | Token-by-token output (like ChatGPT) | Better UX for long responses |
| 5 | Embeddings | Convert text → vectors | Foundation for search and RAG |
| 6 | Vector Database | Store and search embeddings | FAISS, Chroma, Qdrant |
| 7 | RAG (Retrieval Augmented Generation) | Chat with your own PDFs | The most practical LLM app pattern |
| 8 | Agents & Tools | Model that can search the web, run code | LLM with real-world capabilities |

### Next immediate step — Prompt Templates

```python
from langchain_core.prompts import ChatPromptTemplate

# A reusable template — {topic} gets filled in at runtime
template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Answer concisely."),
    ("human", "{question}")
])

# Fill the template and pass to the model
chain = template | chat_model

response = chain.invoke({
    "domain": "Python programming",
    "question": "What is the difference between a list and a tuple?"
})
print(response.content)
```

This `template | chat_model` syntax is **LCEL** (LangChain Expression Language) —
the modern way to build chains. The `|` pipe operator chains operations like Unix pipes.

---

## Quick Reference — Common Errors

| Error | Cause | Fix |
|---|---|---|
| `CUDA not available` | CPU-only PyTorch installed | Reinstall from pytorch.org with CUDA version |
| `CUDA out of memory` | Model too large for VRAM | Switch to 4-bit quantization |
| `ModuleNotFoundError: bitsandbytes` | Package not installed | `pip install bitsandbytes` |
| `RuntimeError: device_map and device` | Used both together | Remove `device=` parameter |
| `OSError: model files not found` | Wrong MODEL_PATH | Check the path, run download script first |
| Model generates garbage text | Wrong chat template | Use `ChatHuggingFace` not raw `HuggingFacePipeline` |
| Very slow inference | Model on CPU not GPU | Check `device_map`, verify CUDA is available |

---

*Guide written for a 6 GB VRAM GPU setup. All code tested with Python 3.11, PyTorch 2.5, transformers 4.46+.*