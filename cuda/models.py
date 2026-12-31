"""Policy, value and JS checkpoint shapes shared by the CUDA trainer and verifier."""
import json

import numpy as np
import torch
from torch import nn

NAMES = ("landlord", "farmerA", "farmerB")
GAMMA = 0.995


def pad_state_w(w):
    # w is flat (rows*H); rows may be 84 (v4 champion) -> pad to 98 rows with zeros
    arr = np.asarray(w, dtype=np.float32)
    H = 128
    rows = arr.size // H
    out = np.zeros((98, H), dtype=np.float32)
    out[:rows] = arr.reshape(rows, H)
    return out

def load_js_ckpt(path):
    with open(path) as checkpoint:
        return json.load(checkpoint)

def net_from_js(m):
    """convert ac7 (98-dim) or champion (84-dim) model dict to tensors"""
    P = m["P"]; V = m["V"]
    def r(k): return torch.tensor(P[k], dtype=torch.float32)
    p = {
        "W1s": torch.tensor(pad_state_w(P["W1s"])),
        "W1c": torch.tensor(P["W1c"], dtype=torch.float32).reshape(30, 128),
        "b1": r("b1"),
        "W2": r("W2").reshape(128, 128),
        "b2": r("b2"),
        "W3": r("W3"),
        "b3": r("b3"),
    }
    v = {
        "W1": torch.tensor(pad_state_w(V["W1"])),
        "b1": torch.tensor(V["b1"], dtype=torch.float32),
        "W2": torch.tensor(V["W2"], dtype=torch.float32).reshape(128, 128),
        "b2": torch.tensor(V["b2"], dtype=torch.float32),
        "W3": torch.tensor(V["W3"], dtype=torch.float32),
        "b3": torch.tensor(V["b3"], dtype=torch.float32),
    }
    return p, v

def js_from_torch(p, v):
    def f(t): return t.detach().cpu().reshape(-1).tolist()
    return {
        "P": {"W1s": f(p["W1s"]), "W1c": f(p["W1c"]), "b1": f(p["b1"]),
              "W2": f(p["W2"]), "b2": f(p["b2"]), "W3": f(p["W3"]), "b3": f(p["b3"])},
        "V": {"W1": f(v["W1"]), "b1": f(v["b1"]), "W2": f(v["W2"]),
              "b2": f(v["b2"]), "W3": f(v["W3"]), "b3": f(v["b3"])},
    }

# ----------------------------- torch modules -----------------------------
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1s = nn.Parameter(torch.zeros(98, 128))
        self.W1c = nn.Parameter(torch.zeros(30, 128))
        self.b1 = nn.Parameter(torch.zeros(128))
        self.W2 = nn.Parameter(torch.zeros(128, 128))
        self.b2 = nn.Parameter(torch.zeros(128))
        self.W3 = nn.Parameter(torch.zeros(128))
        self.b3 = nn.Parameter(torch.zeros(1))
    def forward_packed(self, xs, cands, candidate_rows):
        pre = torch.addmm(self.b1, xs, self.W1s)
        h1 = torch.tanh(pre[candidate_rows] + cands @ self.W1c)
        h2 = torch.tanh(torch.addmm(self.b2, h1, self.W2))
        return h2 @ self.W3 + self.b3[0]

    def forward(self, xs, cands):
        # xs (B,98); cands (B,C,30) masked-to-zero rows okay
        pre = xs @ self.W1s + self.b1                   # (B,H)
        h1 = torch.tanh(pre.unsqueeze(1) + cands @ self.W1c)   # (B,C,H)
        h2 = torch.tanh(h1 @ self.W2 + self.b2)        # (B,C,H)
        scores = h2 @ self.W3 + self.b3.squeeze(0)      # (B,C)
        return scores

class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1 = nn.Parameter(torch.zeros(98, 128))
        self.b1 = nn.Parameter(torch.zeros(128))
        self.W2 = nn.Parameter(torch.zeros(128, 128))
        self.b2 = nn.Parameter(torch.zeros(128))
        self.W3 = nn.Parameter(torch.zeros(128))
        self.b3 = nn.Parameter(torch.zeros(1))
    def forward(self, xs):
        h1 = torch.tanh(xs @ self.W1 + self.b1)
        h2 = torch.tanh(h1 @ self.W2 + self.b2)
        out = (h2 @ self.W3 + self.b3.squeeze(0)).reshape(-1)
        return torch.tanh(out)                          # (B,)

def set_params(net, p):
    with torch.no_grad():
        for k, t in p.items():
            getattr(net, k).copy_(t.to(getattr(net, k).device))
