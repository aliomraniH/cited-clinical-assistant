"""Contrastive fine-tune of a small embedding model on the weak-point pairs (train split only).

  --pairs a    weak-point triplets: (source sentence, faithful paraphrase, wrong claim aimed at a weak point)
  --pairs b    catch-plus-reason triplets: (claim + source, reason for its verdict, reason of another verdict)
  --pairs ab   both, mixed

Loss: multiple-negatives ranking (InfoNCE) with the wrong claim (or wrong reason) as an explicit hard negative;
batches never hold the same text twice, so a source's own paraphrase is never used as an in-batch negative.

Usage:
  python scripts/train_pairs.py --run data/weak_points/<run> --pairs a
Model goes to <run>/models/<pairs>/ (gitignored with the rest of data/).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("WANDB_DISABLED", "true")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pairs", choices=["a", "b", "ab", "none"], required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more triplet files (e.g. symptom negations)")
    ap.add_argument("--name", default=None, help="model folder name (default: the --pairs value)")
    ap.add_argument("--pooling", choices=["model", "cls"], default="model",
                    help="cls builds the model with CLS pooling (how SapBERT is used in the overlap agent)")
    ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-len", type=int, default=256, help="token cap per text (keeps CPU memory in bounds)")
    a = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers

    rows = []
    for name in ("pairs_a", "pairs_b"):
        if name[-1] in a.pairs:
            rows += [json.loads(x) for x in (a.run / f"{name}.jsonl").read_text().splitlines() if x.strip()]
    for path in a.extra:
        rows += [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["split"] == "train"]
    random.Random(a.seed).shuffle(rows)
    ds = Dataset.from_dict({k: [r[k] for r in rows] for k in ("anchor", "positive", "negative")})
    print(f"training on {len(ds)} triplets ({a.pairs})")

    if a.pooling == "cls":
        from sentence_transformers import models as st_models
        word = st_models.Transformer(a.base, max_seq_length=min(64, a.max_len))
        model = SentenceTransformer(modules=[word, st_models.Pooling(word.get_word_embedding_dimension(), "cls"),
                                             st_models.Normalize()], device="cpu")
    else:
        model = SentenceTransformer(a.base, device="cpu")
    model.max_seq_length = a.max_len
    out = a.run / "models" / (a.name or a.pairs)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "ckpt"), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
        learning_rate=a.lr, warmup_steps=0.1, seed=a.seed, batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no", logging_steps=20, report_to=[], use_cpu=True)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=ds,
                                         loss=MultipleNegativesRankingLoss(model))
    trainer.train()
    model.save(str(out))
    (out / "train_info.json").write_text(json.dumps({"base": a.base, "pairs": a.pairs, "extra": [str(p) for p in a.extra], "pooling": a.pooling, "triplets": len(ds),
                                                     "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "seed": a.seed, "max_len": a.max_len}, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
