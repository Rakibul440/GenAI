from langchain_huggingface import  HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(
    model_name="D:/GenAI/local-llm/models/all-MiniLM-L6-v2",
    model_kwargs={
        "device" : "cuda"
    }
)

vector = embedding.embed_query(
    "Delhi is the capital of india."
)

print(len(vector))
print(str(vector))