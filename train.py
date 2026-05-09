import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import TinyCNN # Import our architecture

# 1. Prepare data
tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=tfm), batch_size=128, shuffle=True)
test_loader  = DataLoader(datasets.MNIST('./data', train=False, download=True, transform=tfm), batch_size=256)

# 2. Configure hardware and model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
model = TinyCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 3. Training loop
print("Starting training...")
for epoch in range(3):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
    
    # Evaluate accuracy at each epoch
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
    print(f"Epoch {epoch+1} | Acc: {correct/len(test_loader.dataset):.4f}")

# 4. SAVE THE MODEL (This is the key step)
torch.save(model.state_dict(), 'tinycnn_weights.pth')
print("Training finished! Weights saved to 'tinycnn_weights.pth'")