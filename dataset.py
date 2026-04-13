import torch
from tokenizer import encode

text = open("data.txt", "r", encoding="utf-8").read()

data = torch.tensor(encode(text), dtype=torch.long)

block_size = 8

def get_batch(batch_size=4):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y
