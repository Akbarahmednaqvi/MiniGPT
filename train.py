import torch
from dataset import get_batch
from model import MiniGPT
from tokenizer import vocab_size

print("Starting training...")
print("Vocab size:", vocab_size)

model = MiniGPT(vocab_size, embed_size=64, num_layers=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(2000):
    x, y = get_batch()
    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "minigpt.pth")
print("Training complete. Model saved.")
