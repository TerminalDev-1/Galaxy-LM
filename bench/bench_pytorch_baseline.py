# Apples-to-apples PyTorch baseline (Softmax + AdamW) vs Galaxy-LM Iter 6
# Dataset: TinyShakespeare (vocab=256, 90/10 split, M=256, D=256, 4 heads, 250 steps)
# Copyright (c) 2026 Talmeez Ahmad
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== PyTorch Baseline (Softmax + AdamW) on {torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} ===")

    with open(r"C:\Galaxy-LM\data\shakespeare.txt", "rb") as f:
        data = torch.tensor(list(f.read()), dtype=torch.long)
    split = int(len(data) * 0.9)
    train_data = data[:split]
    val_data = data[split:]
    print(f"Dataset: TinyShakespeare ({len(data)} bytes -> {len(train_data)} train / {len(val_data)} val)")

    M, D, n_heads, V, steps = 256, 256, 4, 256, 250
    torch.manual_seed(4242)

    class SingleBlockTF(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, D)
            self.wq = nn.Linear(D, D, bias=False)
            self.wk = nn.Linear(D, D, bias=False)
            self.wv = nn.Linear(D, D, bias=False)
            self.wo = nn.Linear(D, D, bias=False)
            self.wh = nn.Linear(D, V, bias=False)
            for p in self.parameters():
                nn.init.normal_(p, 0.0, 0.06)

        def forward(self, x):
            B, T = x.shape
            h = self.emb(x)
            q = self.wq(h).view(B, T, n_heads, D // n_heads).transpose(1, 2)
            k = self.wk(h).view(B, T, n_heads, D // n_heads).transpose(1, 2)
            v = self.wv(h).view(B, T, n_heads, D // n_heads).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(B, T, D)
            h_out = h + self.wo(attn)
            return self.wh(h_out)

    model = SingleBlockTF().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Warmup
    for s in range(2):
        xb = train_data[:M].unsqueeze(0).to(device)
        yb = train_data[1:M+1].unsqueeze(0).to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb).view(-1, V), yb.view(-1))
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    losses = []
    for s in range(1, steps + 1):
        off = ((s - 1) * 197) % (len(train_data) - M)
        xb = train_data[off:off+M].unsqueeze(0).to(device)
        yb = train_data[off+1:off+M+1].unsqueeze(0).to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, V), yb.view(-1))
        loss.backward()
        opt.step()
        if s in (1, 50, 100, 150, steps):
            losses.append((s, loss.item()))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tps = (steps * M) / elapsed

    for s, lv in losses:
        print(f"  step {s:3d}/{steps} | train_loss = {lv:.4f} ({lv / math.log(2):.3f} BPC)")

    # Held-out validation BPC over 20 non-overlapping chunks
    model.eval()
    val_chunks = min(20, (len(val_data) - 1) // M)
    val_sum = 0.0
    with torch.no_grad():
        for vc in range(val_chunks):
            off = vc * M
            xb = val_data[off:off+M].unsqueeze(0).to(device)
            yb = val_data[off+1:off+M+1].unsqueeze(0).to(device)
            val_sum += F.cross_entropy(model(xb).view(-1, V), yb.view(-1)).item()
    val_bpc = (val_sum / val_chunks) / math.log(2)
    peak_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
    res_mb = (torch.cuda.max_memory_reserved() / (1024 * 1024)) if device.type == "cuda" else 0.0

    print(f"  >> PyTorch VAL BPC = {val_bpc:.4f} | {tps:.1f} tok/s | Peak alloc={peak_mb:.1f} MiB, reserved={res_mb:.1f} MiB")

if __name__ == "__main__":
    main()
