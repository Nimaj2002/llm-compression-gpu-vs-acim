"""Short CPU fine-tuning of an FFN-pruned GPT-2 (stand-in for the Kaggle 1-epoch recipe when its checkpoint is not at hand).
Same recipe shape as the notebook (AdamW 5e-5.. , warmup + linear decay, WikiText-2 train), but only --steps steps.
usage: python finetune_cpu.py --ffn 1536 --steps 300  -> results/ckpt_pruned{ffn}.pt (state_dict loadable by analog_sim.load_model(ckpt=))"""
import argparse, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analog_sim as A
from transformers import get_linear_schedule_with_warmup
ap = argparse.ArgumentParser(); ap.add_argument("--ffn", type=int, default=1536); ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bs", type=int, default=4); ap.add_argument("--seq", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-4)
a = ap.parse_args(); torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m, L = A.load_model(dev)
for b in range(12): A.prune_block_ffn(m, b, a.ffn)
for p in m.parameters(): p.requires_grad_(True)
val = A.Data(8); print("pruned, no FT: ppl", round(A.ppl(m, val, dev), 2), flush=True)
tr = A.Data(10**6, split="train", ctx=a.seq).w; n = len(tr)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, 20, a.steps); g = torch.Generator().manual_seed(0); perm = torch.randperm(n, generator=g); t0 = time.time()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"ckpt_pruned{a.ffn}.pt")
def save():
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, out); print("saved", out, flush=True)   # saved before the final eval so a crash cannot lose it
m.train()
for s in range(a.steps):
    x = tr[perm[(s * a.bs) % (n - a.bs): (s * a.bs) % (n - a.bs) + a.bs]].to(dev)
    loss = m(x, labels=x).loss; opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
    if s % 25 == 0: print(f"step {s}/{a.steps} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    if (s + 1) % 50 == 0 or s + 1 == a.steps: save()
m.eval(); del opt, sch; import gc; gc.collect()
print("fine-tuned: ppl", round(A.ppl(m, val, dev), 2), flush=True)
