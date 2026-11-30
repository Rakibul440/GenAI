from embeddings import OpenRouterEmbeddings

embeddings = OpenRouterEmbeddings()

# Single query
vector = embeddings.embed_query(
    "What is machine learning?"
)

print("Vector dimensions:", len(vector))

# Multiple documents
documents = [
    "Python is a programming language.",
    "C++ is used for system programming.",
    "Machine learning uses data to train models."
]

vectors = embeddings.embed_documents(documents)

print("Total embeddings:", len(vectors))