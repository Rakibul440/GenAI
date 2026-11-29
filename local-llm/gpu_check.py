import torch

print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("GPU Name:", torch.cuda.get_device_name(0))

    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"Total VRAM: {total_vram:.2f} GB")

    used = torch.cuda.memory_allocated(0) / 1024**3
    print(f"Currently Used VRAM: {used:.2f} GB")


    free, total = torch.cuda.mem_get_info(0)
    print(f"Free VRAM: {free / 1024**3:.2f} GB")

    print("CUDA Version (PyTorch built with):", torch.version.cuda)

else:
    print("\n[ERROR] CUDA not available!")
    print("Fix: Reinstall PyTorch with the correct CUDA version from pytorch.org")
    