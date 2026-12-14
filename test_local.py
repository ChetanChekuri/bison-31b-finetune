"""No GPU, network access or checkpoint downloads required."""

import tempfile
from pathlib import Path

import torch
from model import (
    META,
    PREFIX,
    Gemma4TextModel,
    Reader,
    config,
    layout,
    load_text,
    rows,
    structure,
)
from safetensors.torch import save_file
from train import parity, plan, restore, save, tokens, update

torch.manual_seed(135)
torch.set_num_threads(2)
assert len(structure()[0].state_dict()) == 832
with tempfile.TemporaryDirectory() as d:
    folder = Path(d)
    cfg = config(True)
    source = Gemma4TextModel(cfg)
    data = {PREFIX + k: v for k, v in source.state_dict().items()}
    data["lm_head.weight"] = torch.randn(256, 32)
    index = {k: str(i % 2) + ".safetensors" for i, k in enumerate(data)}
    for shard in set(index.values()):
        save_file(
            {k: v for k, v in data.items() if index[k] == shard}, str(folder / shard)
        )
    with torch.device("meta"):
        meta = Gemma4TextModel(cfg)
    restored, head = load_text(meta, index, "cpu", folder, [5, 1, 8, 3], torch.float32)
    assert torch.equal(head, data["lm_head.weight"][[5, 1, 8, 3]])
    for k, v in source.state_dict().items():
        assert torch.equal(v, restored.state_dict()[k]), k
    inp = layout(rows("sample")[:1], "cpu", 1024)[0]
    inp["input_ids"] %= 256
    with torch.no_grad():
        torch.testing.assert_close(
            source(**inp).last_hidden_state, restored(**inp).last_hidden_state
        )
    print("Two-shard loader passed")
    m = Reader("cpu", True)
    parity(m)
    opt = torch.optim.AdamW(m.params().values(), lr=5e-5)
    batch = [rows("sample")[4:7]]
    update(m, opt, batch)
    path = folder / "snapshot.pt"
    save(m, opt, path, 1, {"test": True})
    update(m, opt, batch)
    goal = {k: v.clone() for k, v in m.params().items()}
    assert restore(m, opt, path, {"test": True}) == 1
    update(m, opt, batch)
    assert all(torch.equal(v, goal[k]) for k, v in m.params().items())
    print("Exact CPU resume passed")
r = {"parts": [[4, 6, 2], [7, 8], [9, 10]], "w": 1.0, "y": [0, 1], "sizes": [2, 2]}
inp, _ = layout([r, r], "cpu", 3)
assert inp["position_ids"][0].tolist() == [0, 1, 2, 3, 4, 3, 4] * 2
full = inp["attention_mask"]["full_attention"][0, 0]
sliding = inp["attention_mask"]["sliding_attention"][0, 0]
assert full[0].nonzero().flatten().tolist() == [0, 1, 2]
assert full[5].nonzero().flatten().tolist() == [0, 1, 2, 5, 6]
assert sliding[5].nonzero().flatten().tolist() == [1, 2, 5]
assert sliding[6].nonzero().flatten().tolist() == [2, 5, 6]
assert sum(tokens(g) for _, g, _ in plan(4, False)) == 4_000_000
for name in META["splits"]:
    for row in rows(name):
        assert len(row["parts"]) == len(row["y"]) + 1 == len(row["sizes"]) + 1
        assert sum(map(len, row["parts"])) == row["n"] <= 2176
        assert all(0 <= y < s <= 4 for y, s in zip(row["y"], row["sizes"], strict=True))
print("Mask isolation, sliding window, labels and complete token plan passed")
