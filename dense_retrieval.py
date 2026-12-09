"""E5 dense retrieval experiments for the DATA304 final project (GPU required)."""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


SEED = 42
TOP_K = 10
MODEL_NAME = "intfloat/e5-base-v2"
MODEL_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
WORD_RE = re.compile(r"\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]+\]\]", flags=re.IGNORECASE)


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def clean_review(text: str) -> str:
    text = html.unescape(text or "")
    text = HTML_TAG_RE.sub(" ", text)
    text = VIDEO_RE.sub(" ", text)
    return " ".join(text.split())


def review_query(instance: dict, words_per_review: int = 80) -> str:
    """Keep a short portion of every review so early reviews do not crowd out later ones."""
    snippets = []
    for review in instance.get("reviews", []):
        words = WORD_RE.findall(clean_review(review.get("text", "")))
        snippets.append(" ".join(words[:words_per_review]))
    return " ".join(snippets)


def product_passage(item: dict) -> str:
    return " ".join(
        f"{label}: {item.get(key) or ''}"
        for label, key in (
            ("Title", "title"),
            ("Store", "store"),
            ("Features", "features"),
            ("Description", "description"),
        )
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_encoder(cache_dir: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Run this script on the SageMaker L4 notebook.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(cache_dir), trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(cache_dir), trust_remote_code=False
    )
    device = torch.device("cuda")
    model.to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}; mixed precision: {amp_dtype}", flush=True)
    print(f"Encoder: {MODEL_NAME}@{MODEL_REVISION}", flush=True)
    return tokenizer, model, device, amp_dtype


def pooled_embeddings(model, token_batch: dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(**token_batch)
    mask = token_batch["attention_mask"].unsqueeze(-1).to(outputs.last_hidden_state.dtype)
    pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return F.normalize(pooled.float(), p=2, dim=1)


def encode_texts(
    texts: list[str],
    prefix: str,
    tokenizer,
    model,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_length: int,
    batch_size: int,
    with_grad: bool = False,
) -> torch.Tensor:
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = [prefix + text for text in texts[start : start + batch_size]]
        tokens = tokenizer(
            batch,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        grad = torch.enable_grad() if with_grad else torch.inference_mode()
        with grad:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                embeddings = pooled_embeddings(model, tokens)
        chunks.append(embeddings)
    if not chunks:
        return torch.empty((0, model.config.hidden_size), dtype=torch.float32, device=device)
    return torch.cat(chunks, dim=0)


def embed_catalog(catalog: list[dict], tokenizer, model, device, amp_dtype, args):
    model.eval()
    texts = [product_passage(item) for item in catalog]
    embeddings = encode_texts(
        texts, "passage: ", tokenizer, model, device, amp_dtype,
        args.max_product_length, args.inference_batch_size,
    )
    return embeddings


def ranked_predictions(
    queries: list[dict], item_ids: list[str], product_vectors: torch.Tensor,
    tokenizer, model, device, amp_dtype, args,
) -> list[list[str]]:
    model.eval()
    query_texts = [review_query(query, args.words_per_review) for query in queries]
    all_predictions: list[list[str]] = []
    for start in range(0, len(queries), args.inference_batch_size):
        vectors = encode_texts(
            query_texts[start : start + args.inference_batch_size],
            "query: ", tokenizer, model, device, amp_dtype,
            args.max_query_length, args.inference_batch_size,
        )
        scores = vectors @ product_vectors.T
        top_indices = torch.topk(scores, k=TOP_K, dim=1).indices.cpu().tolist()
        all_predictions.extend([[item_ids[i] for i in row] for row in top_indices])
    return all_predictions


def make_split(train: list[dict], fraction: float, seed: int):
    indices = list(range(len(train)))
    random.Random(seed).shuffle(indices)
    n_valid = max(1, int(len(indices) * fraction))
    return indices[n_valid:], indices[:n_valid]


def score_recall(queries: list[dict], predictions: list[list[str]]) -> float:
    hits = sum(query["item_id"] in predicted for query, predicted in zip(queries, predictions))
    return hits / max(1, len(queries))


def validate_dense(catalog, train, tokenizer, model, device, amp_dtype, args):
    _, valid_indices = make_split(train, args.validation_fraction, args.seed)
    valid = [train[index] for index in valid_indices]
    item_ids = [item["item_id"] for item in catalog]
    started = time.time()
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    predictions = ranked_predictions(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    recall = score_recall(valid, predictions)
    print(f"Validation Recall@10: {recall:.5f} ({len(valid):,} queries)", flush=True)
    print(f"Validation elapsed: {time.time() - started:.1f}s", flush=True)
    return recall


def fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices):
    catalog_by_id = {item["item_id"]: item for item in args.catalog}
    pairs = [
        (review_query(train[index], args.words_per_review), product_passage(catalog_by_id[train[index]["item_id"]]))
        for index in train_indices
    ]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = (len(pairs) + args.batch_size - 1) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_fraction))

    def schedule(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    rng = random.Random(args.seed)
    global_step = 0
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        loss_total = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start : start + args.batch_size]
            if len(batch_indices) < 2:
                continue
            queries = [pairs[index][0] for index in batch_indices]
            products = [pairs[index][1] for index in batch_indices]
            optimizer.zero_grad(set_to_none=True)
            q_vectors = encode_texts(
                queries, "query: ", tokenizer, model, device, amp_dtype,
                args.max_query_length, len(queries), with_grad=True,
            )
            p_vectors = encode_texts(
                products, "passage: ", tokenizer, model, device, amp_dtype,
                args.max_product_length, len(products), with_grad=True,
            )
            logits = (q_vectors @ p_vectors.T) * args.contrastive_scale
            labels = torch.arange(len(batch_indices), device=device)
            loss = F.cross_entropy(logits, labels)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            loss_total += float(loss.detach().item())
            batches += 1
            global_step += 1
            if global_step % args.log_every == 0:
                print(
                    f"epoch={epoch + 1}/{args.epochs} step={global_step}/{total_steps} "
                    f"loss={loss_total / max(1, batches):.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
        print(
            f"Epoch {epoch + 1}: mean loss={loss_total / max(1, batches):.4f}",
            flush=True,
        )
    return model


def write_submission(queries, predictions, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for query, ranked in zip(queries, predictions):
            row = {"query_id": query["query_id"]}
            row.update({f"item_id_{rank}": item_id for rank, item_id in enumerate(ranked, 1)})
            writer.writerow(row)
    print(f"Saved {len(queries):,} rows to {output}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dense_validate", "finetune_validate", "submit"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/home/ec2-user/SageMaker/hf"))
    parser.add_argument("--output", type=Path, default=Path("outputs/studentID_dense_final.csv"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--inference-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-query-length", type=int, default=512)
    parser.add_argument("--max-product-length", type=int, default=384)
    parser.add_argument("--words-per-review", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-fraction", type=float, default=0.06)
    parser.add_argument("--contrastive-scale", type=float, default=20.0)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    catalog = load_json(args.data_dir / "catalog.json")
    if len(catalog) != 50_000:
        raise ValueError(f"Expected 50,000 catalog items, found {len(catalog):,}")
    item_ids = [item["item_id"] for item in catalog]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Catalog item_id values must be unique")
    train = load_json(args.data_dir / "train_gold.json")
    if len(train) != 20_000:
        raise ValueError(f"Expected 20,000 training instances, found {len(train):,}")
    args.catalog = catalog
    tokenizer, model, device, amp_dtype = load_encoder(args.cache_dir)

    if args.mode == "dense_validate":
        validate_dense(catalog, train, tokenizer, model, device, amp_dtype, args)
        return

    if args.mode == "finetune_validate":
        train_indices, valid_indices = make_split(train, args.validation_fraction, args.seed)
        model = fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices)
        valid = [train[index] for index in valid_indices]
        product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
        predictions = ranked_predictions(
            valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
        )
        recall = score_recall(valid, predictions)
        print(f"Fine-tuned validation Recall@10: {recall:.5f} ({len(valid):,} queries)", flush=True)
        return

    model = fine_tune(train, tokenizer, model, device, amp_dtype, args, list(range(len(train))))
    test = load_json(args.data_dir / "test_queries.json")
    if len(test) != 19_858:
        raise ValueError(f"Expected 19,858 test queries, found {len(test):,}")
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    predictions = ranked_predictions(
        test, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    write_submission(test, predictions, args.output)


if __name__ == "__main__":
    main()
