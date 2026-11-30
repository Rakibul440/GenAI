from huggingface_hub import snapshot_download

# MODEL_ID = "Qwen/Qwen3-1.7B"

# snapshot_download(
#     repo_id = MODEL_ID,
#     local_dir = "./models/Qwen3-1.7B/"
# )

# print("Model Download successfully!")
# print("Files are in: ./models/Qwen3-1.7B")

def download_model(model_id,local_dir):
    print(f"Downloading: {model_id}")
    
    snapshot_download(
        repo_id = model_id,
        local_dir = local_dir
    )
    
    print(f"Model downloaded successfully: {local_dir}")


# Download Qwen3

# download_model(
#     model_id="Qwen/Qwen3-1.7B",
#     local_dir="./models/Qwen3-1.7B/"
# )


# Download Embedding model -> all-MiniLM-L6-v2

# download_model(
#     model_id="sentence-transformers/all-MiniLM-L6-v2",
#     local_dir="./models/all-MiniLM-L6-v2/"
# )