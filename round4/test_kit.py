"""Run from kit with PYTHONPATH=. and --tiny. Never fetches model weights."""

import torch
from measure import measure
from train4 import Reader, group_rows, objective, pack, read, restore

torch.manual_seed(102)
m = Reader("cpu", True)
restore(m, "tiny/adapter-4.safetensors")
m.eval()
rows = read("train")
groups = group_rows(rows)
doc = next(x for x in rows if x["kind"] == "invoice")
wide = next(x for x in rows if 10 in x["sizes"])
with torch.no_grad():
    z = m([doc, wide])[0]
    for j in range(15):
        one = {
            **doc,
            "parts": [doc["parts"][0], doc["parts"][1 + j]],
            "sizes": [doc["sizes"][j]],
            "y": [doc["y"][j]],
        }
        torch.testing.assert_close(m([one])[0][0], z[j], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(m([wide])[0][0], z[15], atol=2e-5, rtol=1e-5)
    assert torch.isfinite(z[15, :10]).all() and torch.isneginf(z[15, 10:]).all()
    assert torch.isneginf(z[1, 2:]).all()
    assert z.shape == (16, 26)
print("15 independent suffixes and 10-way neighbor match, padding masked")
# Analytic score fixtures.
r = dict(id=0, kind="knowledge", y=[1], d=[2])
assert abs(measure([r], {0: [[0.1, 0.3, 0.6]]})["score"] - 75.5) < 1e-6
g = next(g for g in groups if g[0]["kind"] == "symmetry")


def delta(rows):
    return {
        x["id"]: [[float(x["y"][0] == i) for i in range(x["sizes"][0])]] for x in rows
    }


assert measure(g, delta(g))["score"] == 100
r = delta(g)
r[g[0]["id"]][0].reverse()
assert measure(g, r)["score"] == 0
correct = {
    doc["id"]: [
        [float(y == i) for i in range(n)] for y, n in zip(doc["y"], doc["sizes"])
    ]
}
assert measure([doc], correct)["score"] == 100
correct[doc["id"]][1].reverse()
assert measure([doc], correct)["score"] == 0
print("Decline, semantic permutations, document all-pass fixtures passed")
# Check the loss gradient over the entire corpus with arbitrary masked logits.
for b in pack(groups):
    sizes = torch.tensor([s for x in b for s in x["sizes"]])
    y = torch.tensor([t for x in b for t in x["y"]])
    logits = torch.randn(len(sizes), 26, requires_grad=True)
    masked = logits.masked_fill(torch.arange(26)[None, :] >= sizes[:, None], -torch.inf)
    refs = {}
    pos = 0
    for x in b:
        if x["kind"] == "replay":
            refs[x["id"]] = masked[pos : pos + 1].detach().softmax(-1)
        pos += len(x["sizes"])
    v = objective(b, masked, y, refs)
    v.backward()
    assert torch.isfinite(v) and logits.grad.isfinite().all()
print("Finite gradients for all training groups")
