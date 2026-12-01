from langchain_huggingface import  HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="D:/GenAI/local-llm/models/all-MiniLM-L6-v2",
    model_kwargs={
        "device" : "cuda"
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)

documents = [
    "Python is a high-level programming language known for its simplicity and readability. It is widely used in web development, automation, data science,and artificial intelligence.",
    "Machine learning is a subset of artificial intelligence that enables computers to learn patterns from data and make predictions without being explicity programmed for every task.",
    "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers to learn complex patterns from large datasets.",
    "Natural Language Processing (NLP) is a field of artificial intelligence that focuses on enabling computers to understand, interpret, and generate human language.",
    "Large Language Models (LLMs) are AI models trained on massive amounts of text data. They can perform tasks such as text generation, summarization, translation, and question answering.",
    "Cybersecurity focuses on protecting computer systems, networks, and sensitive information from unauthorized access and malicious activities."
]

vectors = embedding.embed_documents(documents)

print("Total documents:", len(documents))
print("Total embeddings:", len(vectors))
print("Dimensions:", len(vectors[0]))