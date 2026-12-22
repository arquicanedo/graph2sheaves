"""Saves the vector that BERT gives to each use. Needs PyTorch and transformers: see README.md."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from uses import HERE, brown_uses, semcor_uses

MODEL = 'google-bert/bert-base-uncased'
DEMO = 'fly'


# The mean of the last four layers over the pieces of the word, in its sentence
def embed(uses):
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).to(device).eval()
    order = sorted(range(len(uses)), key=lambda i: len(uses[i][0]))
    rows = [None] * len(uses)
    for start in range(0, len(order), 64):
        batch = order[start:start + 64]
        tokens = tokenizer([uses[i][0] for i in batch], is_split_into_words=True, return_tensors='pt',
                           padding=True, truncation=True)
        with torch.no_grad():
            layers = model(**tokens.to(device), output_hidden_states=True).hidden_states[-4:]
        vectors = torch.stack(layers).mean(0).cpu().numpy()
        for row, i in enumerate(batch):
            pieces = [k for k, w in enumerate(tokens.word_ids(row)) if w == uses[i][1]]
            assert pieces, uses[i]
            rows[i] = vectors[row, pieces].mean(0)
    return np.array(rows, dtype='float32')


if __name__ == '__main__':
    groups = {'brown ' + DEMO: brown_uses(DEMO), **semcor_uses()}
    flat = [u for uses in groups.values() for u in uses]
    vectors, start, result = embed(flat), 0, {}
    for name, uses in groups.items():
        result[name] = vectors[start:start + len(uses)]
        start += len(uses)
    np.savez_compressed(HERE / 'data' / 'vectors.npz', **result)
    print(len(flat), 'uses of', len(groups), 'words')
