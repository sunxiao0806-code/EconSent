"""Proposed sentiment/ranking model. No automatic model downloads."""
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("Full", "K-A", "LLM-A", "KG-A")
BASELINES = ("BiLSTM-CRF", "BERT-CRF", "Word2vec-BiLSTM-CRF", "BERT-BiLSTM-CRF")


def local_glm(path, device, load_model=True):
    from transformers import AutoModel, AutoTokenizer
    options = dict(trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, **options)
    if not load_model:
        return tokenizer, None
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    wrapper = AutoModel.from_pretrained(path, torch_dtype=dtype, **options)
    base = getattr(wrapper, "transformer", wrapper)
    if not hasattr(base, "embedding") or getattr(base, "pre_seq_len", None):
        raise ValueError("Use a compatible unmodified ChatGLM3-6B checkpoint")
    return tokenizer, base.requires_grad_(False).eval()


def window_mean(x, valid, width):
    """Mean of nonempty block means, excluding right padding."""
    b, n, d = x.shape
    pad = (-n) % width
    mask = F.pad(valid, (0, pad)).view(b, -1, width, 1)
    values = F.pad(x, (0, 0, 0, pad)).reshape(b, -1, width, d)
    count = mask.sum(2)
    pooled = (values * mask).sum(2) / count.clamp_min(1)
    return pooled.sum(1) / (count > 0).sum(1).clamp_min(1)


class HopAttention(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.emb = nn.Embedding(size+1, dim, padding_idx=0)
        self.scorers = nn.ModuleList([nn.Linear(3*dim, 1, bias=False) for _ in range(2)])
        self.out = nn.Linear(2*dim, dim, bias=False)

    def forward(self, q, hops):
        pooled = []
        for k, scorer in enumerate(self.scorers):
            ids = hops[:, k]
            x = self.emb(ids)
            query = q[:, None].expand_as(x)
            logits = scorer(torch.cat((query, x, query*x), -1)).squeeze(-1)
            # Avoid softmax(-inf,...,-inf) on a missing hop.
            weights = logits.masked_fill(ids == 0, torch.finfo(logits.dtype).min).softmax(1)
            weights = weights * (ids != 0)
            pooled.append((weights.unsqueeze(-1)*x).sum(1))
        return self.out(torch.cat(pooled, -1))


class EconSent(nn.Module):
    def __init__(self, c, vocab_size, entity_count, glm=None):
        super().__init__()
        self.c = c
        self.glm = glm
        d, v = c["dim"], c["variant"]
        self.heads = c["heads"]
        self.llm = v != "LLM-A"
        self.ka = v != "K-A"
        self.kg = v != "KG-A"
        self.word = nn.Embedding(vocab_size, d, padding_idx=0)
        self.position = nn.Embedding(c["length"], d)
        self.segment = nn.Embedding(2, d)
        self.norm = nn.LayerNorm(d)

        def layer():
            return nn.TransformerEncoderLayer(d, self.heads, 4*d, c["dropout"],
                                              activation="gelu", batch_first=True)
        if self.ka:
            self.visible_layer = layer()
        if self.llm:
            if glm is None:
                self.layers = nn.ModuleList([layer() for _ in range(4)])
                hidden = d
            else:
                hidden = glm.config.hidden_size
                if self.ka:
                    self.adapter = nn.Linear(d, hidden, bias=False)
                    nn.init.normal_(self.adapter.weight, std=.0001)
            self.mix = nn.Parameter(torch.zeros(4))
            self.text = nn.Sequential(nn.Linear(hidden, d), nn.GELU())
        else:
            hidden = d
        if self.kg:
            self.query = nn.Sequential(nn.Linear(hidden, d), nn.GELU())
            self.hops = HopAttention(entity_count, d)
        self.head = nn.Sequential(nn.Dropout(c["dropout"]), nn.Linear(3*d, 3))

    def train(self, mode=True):
        super().train(mode)
        if self.glm is not None:
            self.glm.eval()
        return self

    def glm_states(self, ids, x, pos, visible, scale):
        # Native ChatGLM3 uses [sequence,batch,hidden]. The custom boolean
        # full_attention_mask has True for blocked pairs, unlike SDPA's mask.
        native = self.glm.embedding(ids)
        if native.shape[:2] != (ids.size(1), ids.size(0)):
            raise RuntimeError("Expected sequence-first ChatGLM3 embeddings")
        if self.ka:
            native = (native + self.adapter(x).transpose(0, 1).to(native.dtype))
            native = native * scale.transpose(0, 1).to(native.dtype)
        result = self.glm(input_ids=ids, inputs_embeds=native, position_ids=pos,
                          full_attention_mask=~visible[:, None], use_cache=False,
                          output_hidden_states=True, return_dict=True)
        return [h.transpose(0, 1).float() for h in result.hidden_states[-4:]]

    def forward(self, inputs):
        ids, pos, seg, valid, trunk, visible, hops = inputs
        x = self.norm(self.word(ids) + self.position(pos) + self.segment(seg))
        scale = torch.where(trunk, 1., self.c["fusion"]).unsqueeze(-1)
        blocked = (~visible).repeat_interleave(self.heads, dim=0)
        if self.ka:
            x = self.visible_layer(x*scale, src_mask=blocked)
        pool = lambda h, m: window_mean(h, m, self.c["window"])
        base = pool(x, trunk)
        zero = torch.zeros_like(base)
        ge = base if self.ka else zero
        if self.llm:
            if self.glm is None:
                states = []
                for layer in self.layers:
                    x = layer(x, src_mask=blocked)
                    states.append(x)
            else:
                states = self.glm_states(ids, x, pos, visible, scale)
            pooled = torch.stack([pool(h, valid) for h in states])
            sw = (self.mix.softmax(0)[:, None, None]*pooled).sum(0)
            llm = self.text(sw)
        else:
            sw, llm = base, zero
        kg = self.hops(self.query(sw), hops) if self.kg else zero
        return self.head(torch.cat((ge, kg, llm), dim=-1))
