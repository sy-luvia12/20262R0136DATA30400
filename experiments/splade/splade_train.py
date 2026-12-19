"""Fine-tune SPLADE (learned sparse retrieval) on review-set -> product pairs. CUDA, MPS or CPU.

Start: naver/splade-cocondenser-ensembledistil (MS MARCO, see experiments.md section 19).
Loss: InfoNCE over sparse dot products with in-batch negatives plus one mined hard negative per
query, plus FLOPS regularisation (Formal et al., 2021) that keeps the vectors sparse:

    FLOPS(X) = sum_j (mean_i X_ij)^2,    loss = CE + lambda_q FLOPS(Q) + lambda_d FLOPS(D)

Queries are a random 3-5 review subset of each training review set (validation queries have 3
reviews, test queries 5). Hard negatives come from an E5 v1 encoder's mined lists (pipeline.py mine).

    # validation run: train on the 16,000-set split, report R@10 on the 4,000 held-out sets
    python experiments/splade/splade_train.py --split val --negatives val_r3_neg.json --out work/splade_ft_val
    # full run: all 20,000 sets, for the test set
    python experiments/splade/splade_train.py --split full --negatives full_r1all_neg.json --out work/splade_ft_full

Resumable: a checkpoint (model + optimizer + step) is written every --ckpt-every steps to
OUT/ckpt.pt and picked up on restart (Colab sessions get cut).
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / "src"))  # shared modules live in src/
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup

import dense_retrieval as dr
import pipeline as pl

MODEL = "naver/splade-cocondenser-ensembledistil"
REVISION = "49cf4c7b0db5b870a401ddf5e2669993ef3699c7"


def device_and_amp():
    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported()
        return "cuda", (torch.bfloat16 if bf16 else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", None


def splade_rep(model, batch):
    # log1p(relu(.)) is monotone, so max over tokens first: same value as max_t log1p(relu(logit_t)),
    # but only a (batch, vocab) tensor is kept for the backward pass instead of (batch, tokens, vocab)
    logits = model(**batch).logits
    logits = logits.masked_fill(batch["attention_mask"].unsqueeze(-1) == 0, 0)
    return torch.log1p(torch.relu(logits.max(dim=1).values.float()))


def flops(x):
    return (x.abs().mean(0) ** 2).sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("val", "full"), default="val")
    p.add_argument("--negatives", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--temperature", type=float, default=1.0, help="SPLADE scores are unnormalised dot products")
    p.add_argument("--lambda-q", type=float, default=1e-4)
    p.add_argument("--lambda-d", type=float, default=1e-4)
    p.add_argument("--neg-skip", type=int, default=2)
    p.add_argument("--neg-depth", type=int, default=50)
    p.add_argument("--words-per-review", type=int, default=80)
    p.add_argument("--max-query-length", type=int, default=384)
    p.add_argument("--max-product-length", type=int, default=256)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ckpt-every", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (speed test)")
    p.add_argument("--seed", type=int, default=dr.SEED)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.out = args.out.expanduser()
    args.out.mkdir(parents=True, exist_ok=True)

    catalog, train, test = pl.load_data(args.data_dir)
    train_q, _, _ = pl.split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    mined = json.loads(args.negatives.expanduser().read_text())
    passages = [dr.product_passage(item) for item in catalog]

    device, amp = device_and_amp()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForMaskedLM.from_pretrained(MODEL, revision=REVISION).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(train_q) // args.batch_size
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.amp.GradScaler("cuda") if (device == "cuda" and amp == torch.float16) else None

    step = 0
    ckpt = args.out / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"]); step = state["step"]
        print(f"Resumed at step {step}/{total}", flush=True)

    def encode(texts, max_length):
        batch = tok(texts, max_length=max_length, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=amp, enabled=amp is not None):
            return splade_rep(model, batch)

    model.train()
    started, last = time.time(), time.time()
    while step < total:
        epoch, pos = divmod(step, steps_per_epoch)
        order = np.random.RandomState(args.seed + epoch).permutation(len(train_q))
        ids = order[pos * args.batch_size:(pos + 1) * args.batch_size]
        rng = random.Random(args.seed * 100003 + step)
        queries, docs, negs = [], [], []
        taken = {index[train_q[i]["item_id"]] for i in ids}
        for i in ids:
            q = train_q[i]
            k = rng.randint(3, min(5, len(q["reviews"])))
            queries.append(dr.review_query({"reviews": rng.sample(q["reviews"], k)}, args.words_per_review))
            docs.append(passages[index[q["item_id"]]])
            pool = [n for n in mined[q["query_id"]][args.neg_skip:args.neg_depth] if n not in taken]
            neg = rng.choice(pool) if pool else rng.randrange(len(catalog))
            taken.add(neg)
            negs.append(passages[neg])
        Q = encode(queries, args.max_query_length)
        D = encode(docs + negs, args.max_product_length)
        scores = Q @ D.T / args.temperature
        labels = torch.arange(len(ids), device=device)
        loss_ce = F.cross_entropy(scores, labels)
        # FLOPS weights ramp up quadratically over the first third of training (as in SPLADE)
        ramp = min(1.0, (step + 1) / max(1, total // 3)) ** 2
        loss = loss_ce + ramp * (args.lambda_q * flops(Q) + args.lambda_d * flops(D))
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        step += 1
        if step % 20 == 0:
            nnz_q = (Q > 0).float().sum(1).mean().item(); nnz_d = (D > 0).float().sum(1).mean().item()
            print(f"step {step}/{total} ce {loss_ce.item():.4f} nnz q {nnz_q:.0f} d {nnz_d:.0f} "
                  f"{(time.time() - last) / 20:.2f}s/step", flush=True)
            last = time.time()
        if step % args.ckpt_every == 0 or step == total:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, ckpt)
        if args.max_steps and step >= args.max_steps:
            print(f"Stopped at --max-steps after {time.time() - started:.0f}s", flush=True)
            return
    model.save_pretrained(args.out / "model", safe_serialization=True)
    tok.save_pretrained(args.out / "model")
    ckpt.unlink()
    print(f"Saved fine-tuned SPLADE to {args.out / 'model'} ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
