"""Saves BERT's vector for each use, whole and with each hidden word masked. See README.md."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from nouns import HERE, noun_uses

MODEL, AROUND = 'google-bert/bert-base-uncased', 50


# What BERT may read: up to 50 words to each side, with every copy of the hidden word masked
def reading(use, hidden=None):
    start = max(use.at - AROUND, 0)
    words = use.words[start:use.at + AROUND + 1]
    if hidden is not None:
        words = ['[MASK]' if w == use.words[hidden] else w for w in words]
    return words, use.at - start


def embed(readings):
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    order = sorted(range(len(readings)), key=lambda i: len(readings[i][0]))
    rows = np.zeros((len(readings), 768), dtype='float16')
    for start in range(0, len(order), 128):
        batch = order[start:start + 128]
        tokens = tokenizer([readings[i][0] for i in batch], is_split_into_words=True, return_tensors='pt',
                           padding=True, truncation=True)
        for row, i in enumerate(batch):  # a mask must reach BERT as a mask, not as letters
            assert ((tokens['input_ids'][row] == tokenizer.mask_token_id).sum().item()
                    == readings[i][0].count('[MASK]'))
        with torch.no_grad():
            layers = model(**tokens.to(device), output_hidden_states=True).hidden_states[-4:]
        vectors = torch.stack(layers).mean(0).cpu().numpy()
        for row, i in enumerate(batch):
            pieces = [k for k, w in enumerate(tokens.word_ids(row)) if w == readings[i][1]]
            assert pieces, readings[i]
            rows[i] = vectors[row, pieces].mean(0)
    return rows


if __name__ == '__main__':
    uses, _ = noun_uses()
    flat = [u for noun in uses for u in uses[noun]]
    whole = embed([reading(u) for u in flat])
    masked = embed([reading(u, h) for u in flat for h in u.hidden])
    np.savez(HERE / 'data' / 'vectors.npz', whole=whole, masked=masked)
    print(len(uses), 'nouns,', len(whole), 'uses,', len(masked), 'hidden words')
