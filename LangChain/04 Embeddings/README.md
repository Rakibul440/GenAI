# Embeddings: A Teacher's Guide

*Theory first, then step-by-step code with OpenRouter and LangChain.*

## Part 1: Theory

### The problem

Imagine you run the help center of an online store. A customer types:

> "I can't log in, I forgot my credentials"

Your FAQ has an article titled **"How to reset your account password"**.

A keyword search finds nothing. "Log in" and "credentials" never appear in that title. But any human sees the match immediately.

**The core problem is that computers match characters, but humans match meaning.** Embeddings are how we teach computers to match meaning.

### The GPS analogy

Think about GPS coordinates:

- Kolkata → `(22.57, 88.36)`
- Howrah → `(22.59, 88.26)`
- London → `(51.50, -0.12)`

You don't need to know the city names to tell that the first two are close and London is far away. You just compare the numbers.

An embedding is a GPS coordinate for meaning. A model reads a piece of text and gives it a long list of numbers (a vector). Texts with similar meaning get nearby coordinates, and texts with different meaning get distant ones.

The only difference is that a city needs 2 numbers, while meaning needs hundreds or thousands (OpenAI's `text-embedding-3-small` uses **1536**).

### A picture of "meaning space"

Squash those 1536 dimensions down to 2 and you'd see something like this:

```
        ▲
        │   "forgot my password"  •
        │   "can't log in"      •  • "reset credentials"
        │
        │
        │                                   • "track my order"
        │                                   • "where is my parcel"
        │
        │  • "refund my money"
        └──────────────────────────────────────────►
```

Nobody told the model that "password" and "log in" are related. It learned this from reading enormous amounts of text. Words and sentences that appear in similar contexts end up in similar places.

### How do we measure "close"? Cosine similarity

Treat each vector as an arrow. Cosine similarity measures the angle between two arrows:

| Angle between arrows | Cosine similarity | Meaning |
| --- | --- | --- |
| Same direction | ≈ 1 | Very similar meaning |
| Perpendicular | ≈ 0 | Unrelated |
| Opposite | ≈ -1 | Opposite (rare in practice) |

```
cosine(A, B) = (A · B) / (‖A‖ × ‖B‖)
```

Cosine similarity compares direction, not length. A short sentence and a long paragraph about the same topic still point the same way.

### The standard workflow

```
 ONCE (indexing)                          EVERY QUERY
 ───────────────                          ───────────
 FAQ articles                             User question
     │                                         │
     ▼                                         ▼
 embed each one  ──► store vectors        embed the question
                          │                    │
                          └──── compare ◄──────┘
                                   │
                                   ▼
                          top-k most similar articles
```

This is **semantic search**. It is also the retrieval half of **RAG** (Retrieval-Augmented Generation): find the relevant chunks, then hand them to an LLM to answer.

### Other uses

- **Semantic search**, as in the help-center example.
- **RAG chatbots** that answer from your own documents.
- **Recommendations**: "users who liked this article also like…"
- **Clustering** similar support tickets.
- **Duplicate detection**, such as the same question phrased 50 ways.

### Three rules teachers always repeat

1. **Use the same model for documents and queries.** Vectors from different models live in different "cities" and can't be compared.
2. **Scores are not percentages.** 0.45 doesn't mean "45% match." Look at the ranking, not the absolute number.
3. **Embeddings capture similarity, not truth.** "The Earth is flat" and "The Earth is round" will score as very similar, because they're about the same topic.

## Part 2: Code, step by step

### Step 0: Setup

```bash
pip install langchain-core requests python-dotenv numpy
```

Create a `.env` file:

```
OPENROUTER_API_KEY=sk-or-xxxxxxxxxxxx
```

Project layout:

```
project/
├── .env
├── openrouter_embeddings.py   ← Step 1
├── step2_first_vector.py
├── step3_similarity.py
├── step4_faq_search.py
└── step5_vectorstore.py
```

### Step 1: Build the embedding class

Save this as `openrouter_embeddings.py`:

```python
import os
import requests
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

load_dotenv()  # reads OPENROUTER_API_KEY from .env


class OpenRouterEmbeddings(Embeddings):
    def __init__(self, model="openai/text-embedding-3-small"):
        self.model = model
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.url = "https://openrouter.ai/api/v1/embeddings"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}  # many texts in ONE request
        response = requests.post(self.url, headers=self.headers, json=payload, timeout=60)
        response.raise_for_status()  # crash loudly on 401/429/500

        data = response.json()["data"]
        data.sort(key=lambda item: item["index"])  # keep the original order
        return [item["embedding"] for item in data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
```

**Why this shape?** LangChain defines an `Embeddings` interface with two methods:

- `embed_documents` is for the many texts you store.
- `embed_query` is for the single question you ask.

Any class that implements both can plug into every LangChain vector store and retriever. That's why we inherit from `Embeddings`.

**Why the `sort`?** The API returns each result with an `index`. Sorting guarantees that vector #0 belongs to text #0, which matters a lot when you zip texts and vectors together later.

### Step 2: See your first embedding

```python
# step2_first_vector.py
from openrouter_embeddings import OpenRouterEmbeddings

embeddings = OpenRouterEmbeddings()

vector = embeddings.embed_query("I forgot my password")

print("Dimensions:", len(vector))   # 1536
print("First 5 numbers:", vector[:5])
```

You'll see something like `[-0.012, 0.034, -0.007, ...]`.

**What to notice:** these numbers mean nothing individually. Dimension #412 isn't "the password-ness." Meaning is spread across all 1536 numbers together, and only the relationship between vectors matters.

### Step 3: Measure similarity

```python
# step3_similarity.py
import numpy as np
from openrouter_embeddings import OpenRouterEmbeddings

embeddings = OpenRouterEmbeddings()


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


sentences = [
    "My laptop won't turn on",
    "The device does not power up",
    "How to bake a chocolate cake",
]

vectors = embeddings.embed_documents(sentences)

print("laptop vs device :", cosine_similarity(vectors[0], vectors[1]))
print("laptop vs cake   :", cosine_similarity(vectors[0], vectors[2]))
```

**Expected result:** the first score is clearly higher than the second, even though sentences 1 and 2 share almost no words. That is the point of embeddings. Your exact numbers will differ, but the ordering should hold.

### Step 4: Solve the real problem (FAQ search from scratch)

Here is the help-center scenario, using only embeddings and numpy, so you can see exactly what's happening:

```python
# step4_faq_search.py
import numpy as np
from openrouter_embeddings import OpenRouterEmbeddings

embeddings = OpenRouterEmbeddings()

faqs = [
    "How to reset your account password",
    "Track the status of your order",
    "Return or refund a product within 30 days",
    "Update your delivery address",
    "Payment failed but money was deducted",
]

# 1) INDEXING: embed all FAQs once
doc_vectors = np.array(embeddings.embed_documents(faqs))

# 2) QUERY: embed the user's question with the SAME model
query = "I can't log in, I forgot my credentials"
query_vector = np.array(embeddings.embed_query(query))


# 3) COMPARE: cosine similarity against every FAQ
def cosine_all(q, docs):
    return (docs @ q) / (np.linalg.norm(docs, axis=1) * np.linalg.norm(q))


scores = cosine_all(query_vector, doc_vectors)

# 4) RANK: highest score first
for i in np.argsort(scores)[::-1]:
    print(f"{scores[i]:.3f}  {faqs[i]}")
```

**Expected result:** "How to reset your account password" ranks first. A keyword search would have returned nothing, since no words overlap.

The `docs @ q` line computes the dot product against all five FAQs at once. In production with millions of documents, a vector database does this step efficiently.

### Step 5: The LangChain way (vector store)

You just built a tiny vector store by hand. LangChain gives you one ready-made:

```python
# step5_vectorstore.py
from langchain_core.vectorstores import InMemoryVectorStore
from openrouter_embeddings import OpenRouterEmbeddings

embeddings = OpenRouterEmbeddings()

faqs = [
    "How to reset your account password",
    "Track the status of your order",
    "Return or refund a product within 30 days",
    "Update your delivery address",
    "Payment failed but money was deducted",
]

# Embeds every text and stores the vectors, all in one line
store = InMemoryVectorStore.from_texts(faqs, embedding=embeddings)

# Search: embeds the query for you, then ranks
results = store.similarity_search_with_score(
    "my money got cut but the order wasn't placed", k=3
)

for doc, score in results:
    print(f"{score:.3f}  {doc.page_content}")
```

**What happened under the hood:**

1. `from_texts` called your `embed_documents(faqs)`.
2. `similarity_search_with_score` called your `embed_query(...)`.
3. It then did the same cosine ranking you wrote in Step 4.

Your custom class is the only OpenRouter-specific part. Swap `InMemoryVectorStore` for FAISS, Chroma, or pgvector later and nothing else changes.

### Step 6: Turn it into a retriever (the RAG doorway)

```python
retriever = store.as_retriever(search_kwargs={"k": 2})

docs = retriever.invoke("how do I change where my parcel is delivered?")
for d in docs:
    print(d.page_content)
```

A retriever is a standard LangChain component. To build RAG, you pass `docs` into a chat model's prompt: *"Answer using only this context: …"*. That is the whole idea, and it needs no new embedding concepts.

### Step 7: Production habits

**Batch large inputs.** Don't send 50,000 texts in one request:

```python
def embed_documents(self, texts, batch_size=100):
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        payload = {"model": self.model, "input": batch}
        r = requests.post(self.url, headers=self.headers, json=payload, timeout=60)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda x: x["index"])
        all_vectors.extend(item["embedding"] for item in data)
    return all_vectors
```

Other habits worth building:

- **Cache vectors.** Embed once, save to disk or a DB, and don't pay twice.
- **Chunk long documents** into roughly 200–500 word pieces before embedding. One vector per 50-page PDF blurs everything together.
- **Never mix models.** If you change the model, re-embed everything.
- **Check OpenRouter's models page** for the current list of embedding models and their prices. You can swap the `model=` argument freely.

## Check your understanding

In Step 5, the query was *"my money got cut but the order wasn't placed"*. Which FAQ do you expect to rank first, and which one do you think comes a close second? Why might the second one score high even though it's the wrong answer?

Run the code, compare with your prediction, and note what surprised you. That is the most useful moment for learning how embeddings behave.
