"""Bison text-only slot inference and rank-16 attention adapters."""

import gzip
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextConfig,
    Gemma4TextModel,
    Gemma4TextRotaryEmbedding,
)

META = json.loads(Path("inputs/manifest.json").read_text())
PREFIX = "model.language_model."
RANK = 16
ALPHA = 32


def rows(name):
    with gzip.open(f"inputs/{name}.jsonl.gz", "rt") as f:
        result = [json.loads(x) for x in f]
    m = META["splits"][name]
    if len(result) != m["rows"] or sum(r["n"] for r in result) != m["tokens"]:
        raise ValueError(name)
    return result


def packs(data, limit=2176):
    pack = []
    length = 0
    for r in data:
        if r["n"] > limit:
            raise ValueError(f"Pack limit too small for {r['id']}")
        if length + r["n"] > limit:
            yield pack
            pack = []
            length = 0
        pack.append(r)
        length += r["n"]
    if pack:
        yield pack


def layout(pack, device, window):
    ids = []
    row = []
    branch = []
    pos = []
    ends = []
    sizes = []
    targets = []
    weights = []
    for k, r in enumerate(pack):
        prefix = len(r["parts"][0])
        for b, p in enumerate(r["parts"]):
            start = prefix if b else 0
            ids.extend(p)
            row.extend([k] * len(p))
            branch.extend([b] * len(p))
            pos.extend(range(start, start + len(p)))
            if b:
                ends.append(len(ids) - 1)
        sizes.extend(r["sizes"])
        targets.extend(r["y"])
        weights.extend([r["w"]] * len(r["y"]))
    ids, row, branch, pos = torch.tensor([ids, row, branch, pos], device=device)
    # Prefix sees only itself. Each suffix sees itself and its own prefix.
    same = (row[:, None] == row[None, :]) & (
        (branch[None, :] == 0) | (branch[:, None] == branch[None, :])
    )
    delta = pos[:, None] - pos[None, :]
    masks = {
        "full_attention": same[None, None],
        "sliding_attention": (same & (delta >= 0) & (delta < window))[None, None],
    }
    return {
        "input_ids": ids[None],
        "position_ids": pos[None],
        "attention_mask": masks,
        "use_cache": False,
    }, [torch.tensor(t, device=device) for t in (ends, sizes, targets, weights)]


class Adapter(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base = linear
        self.a = nn.Parameter(
            torch.empty(RANK, linear.in_features, device=linear.weight.device)
        )
        self.b = nn.Parameter(
            torch.zeros(linear.out_features, RANK, device=linear.weight.device)
        )
        nn.init.kaiming_uniform_(self.a, a=5**0.5)

    def forward(self, x):
        low = nn.functional.linear(x, self.a.to(x.dtype))
        return self.base(x) + nn.functional.linear(low, self.b.to(x.dtype)) * (
            ALPHA / RANK
        )


def config(tiny=False):
    raw = json.loads(Path("assets/config.json").read_text())["text_config"]
    if tiny:
        raw.update(
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=256,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["sliding_attention", "full_attention"],
            per_layer_config={"01": {"head_dim": 32, "num_key_value_heads": 1}},
        )
    cfg = Gemma4TextConfig.from_dict(raw)
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False
    return cfg


def structure():
    cfg = config()
    with torch.device("meta"):
        m = Gemma4TextModel(cfg)
    index = json.loads(Path("assets/model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    expect = {k.removeprefix(PREFIX) for k in index if k.startswith(PREFIX)}
    if expect != set(m.state_dict()) or "lm_head.weight" not in index:
        raise ValueError("Text checkpoint and Transformers keys differ")
    return m, index


def load_text(m, index, device, folder, letters, dtype):
    # Skip vision tensors and the unused rows of the 262k-way LM head.
    from shard import partition
    keys = partition(m)
    m.to(dtype=dtype).to_empty(device=device)
    m.rotary_emb = Gemma4TextRotaryEmbedding(m.config).to(device)
    m.embed_tokens.embed_scale.fill_(m.config.hidden_size**0.5)
    dest = m.state_dict()
    head = None
    for shard in sorted(set(index.values())):
        with safe_open(str(folder / shard), framework="pt", device="cpu") as f:
            for name, source in index.items():
                if shard != source:
                    continue
                if name == "lm_head.weight":
                    matrix = f.get_slice(name)
                    head = (
                        torch.cat([matrix[i : i + 1] for i in letters])
                        .float()
                        .to(device)
                    )
                elif name.startswith(PREFIX):
                    out = dest.pop(name.removeprefix(PREFIX))
                    x = f.get_tensor(name)
                    if name.removeprefix(PREFIX) in keys:
                        x = x.chunk(torch.distributed.get_world_size())[torch.distributed.get_rank()]
                    if x.shape != out.shape:
                        raise ValueError(name)
                    out.copy_(x)
    if dest or head is None or head.shape != (4, m.config.hidden_size):
        raise ValueError("Missing text tensors or reply head")
    return m, head


class Reader(nn.Module):
    def __init__(self, device, tiny=False):
        super().__init__()
        self.tiny = tiny
        if tiny:
            self.text = Gemma4TextModel(config(True)).to(device)
            head = torch.randn(4, 32, device=device) * 0.1
        else:
            self.text, head = load_text(
                *structure(),
                device,
                Path("weights"),
                META["letter_ids"],
                torch.bfloat16,
            )
        self.register_buffer("head", head)
        self.text.requires_grad_(False)
        for layer in self.text.layers:
            attn = layer.self_attn
            attn.q_proj = Adapter(attn.q_proj)
            attn.o_proj = Adapter(attn.o_proj)
        self.text.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )

    def params(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def forward(self, pack):
        inputs, (ends, sizes, y, w) = layout(
            pack, self.head.device, self.text.config.sliding_window
        )
        if self.tiny:
            inputs["input_ids"] = inputs["input_ids"] % 256
        hidden = self.text(**inputs).last_hidden_state[0, ends]
        logits = hidden.float() @ self.head.T
        cap = self.text.config.final_logit_softcapping
        if cap:
            logits = cap * torch.tanh(logits / cap)
        mask = torch.arange(4, device=logits.device)[None, :] >= sizes[:, None]
        return logits.masked_fill(mask, -torch.inf), y, w
