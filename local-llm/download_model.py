from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen3-1.7B"

snapshot_download(
    repo_id = MODEL_ID,
    local_dir = "./models/Qwen3-1.7B/"
)

print("Model Download successfully!")
print("Files are in: ./models/Qwen3-1.7B")