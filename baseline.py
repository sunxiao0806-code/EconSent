"""Sentence-supervised baselines. Only the final CRF state is observed."""
import random
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def word2vec(embedding, sequences, epochs=5, radius=2, negatives=5):
    """Skip-gram with negative sampling on training documents only."""
    device = embedding.weight.device
    context = nn.Embedding(*embedding.weight.shape).to(device)
    nn.init.zeros_(context.weight)
    opt = torch.optim.Adam([embedding.weight, context.weight], lr=.01)
    counts = torch.bincount(torch.tensor([x for seq in sequences for x in seq]),
                            minlength=embedding.num_embeddings).float()
    noise = counts.pow(.75).to(device)
    for _ in range(epochs):
        random.shuffle(sequences)
        pairs = []
        for seq in sequences:
            for i, token in enumerate(seq):
                for j in range(max(0, i-radius), min(len(seq), i+radius+1)):
                    if j != i:
                        pairs.append((token, seq[j]))
            if len(pairs) >= 2048 or seq is sequences[-1]:
                if not pairs:
                    continue
                a, b = torch.tensor(pairs, device=device).T
                neg = torch.multinomial(noise, len(a)*negatives, replacement=True).view(len(a), -1)
                x = embedding(a)
                pos_score = (x*context(b)).sum(-1)
                neg_score = (x[:, None]*context(neg)).sum(-1)
                loss = -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(-1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                pairs.clear()


class TerminalCRF(nn.Module):
    """Forward algorithm. Return log mass per final label, marginalizing earlier tags."""
    def __init__(self):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(3))
        self.transitions = nn.Parameter(torch.zeros(3, 3))
        self.end = nn.Parameter(torch.zeros(3))

    def forward(self, emissions, valid):
        log_mass = self.start + emissions[:, 0]
        for i in range(1, emissions.size(1)):
            step = torch.logsumexp(log_mass[:, :, None]+self.transitions, 1)+emissions[:, i]
            log_mass = torch.where(valid[:, i, None], step, log_mass)
            log_mass = log_mass - log_mass.amax(-1, keepdim=True)
        return log_mass + self.end


class Baseline(nn.Module):
    def __init__(self, c, vocab_size):
        super().__init__()
        self.bert = None
        self.lstm = None
        dim = c["dim"]
        if "BERT" in c["variant"]:
            from transformers import AutoModel
            self.bert = AutoModel.from_pretrained(c["bert"], local_files_only=True)
            dim = self.bert.config.hidden_size
        else:
            self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        if "BiLSTM" in c["variant"]:
            self.lstm = nn.LSTM(dim, c["dim"]//2, bidirectional=True, batch_first=True)
            dim = c["dim"]
        self.project = nn.Sequential(nn.Dropout(c["dropout"]), nn.Linear(dim, 3))
        self.crf = TerminalCRF()

    def forward(self, inputs):
        ids, valid = inputs
        if self.bert is None:
            x = self.emb(ids)
        else:
            x = self.bert(input_ids=ids, attention_mask=valid.long()).last_hidden_state
        if self.lstm is not None:
            packed = pack_padded_sequence(x, valid.sum(1).cpu(), batch_first=True, enforce_sorted=False)
            x = pad_packed_sequence(self.lstm(packed)[0], batch_first=True)[0]
        return self.crf(self.project(x), valid)
