import torch

print("torch version:", torch.__version__)
print("mps built:", torch.backends.mps.is_built())
print("mps available:", torch.backends.mps.is_available())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)

x = torch.randn(3, 3).to(device)
print(x)