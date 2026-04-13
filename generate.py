import torch
import torch.nn.functional as F
from model import MiniGPT
from tokenizer import encode, decode, vocab_size
from dataset import block_size

model = MiniGPT(vocab_size, embed_size=64, num_layers=2)
model.load_state_dict(torch.load("minigpt.pth"))
model.eval()

def generate(start, max_tokens=100):
    tokens = torch.tensor(encode(start), dtype=torch.long).unsqueeze(0)

    for _ in range(max_tokens):
        logits = model(tokens[:, -block_size:])
        probs = F.softmax(logits[:, -1, :], dim=-1)
        next_token = torch.multinomial(probs, 1)
        tokens = torch.cat([tokens, next_token], dim=1)

    return decode(tokens[0].tolist())

print(generate("hello"))
