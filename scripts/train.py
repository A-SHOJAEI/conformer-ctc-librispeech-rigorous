#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from asr.config import clone_config, ensure_dir, load_config
from asr.data import ASRDataset, collate_batch, flatten_targets
from asr.decode import decode_batch
from asr.metrics import summarize_split_metrics
from asr.models import SpecAugmentScheduler, build_model, ctc_log_probs
from asr.reproducibility import make_generator, resolve_device, seed_worker, set_seed
from asr.tokenizer import Tokenizer
from asr.training import EMA, ThroughputTimer, load_checkpoint, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ASR experiments")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--experiments", nargs="*", default=None, help="Optional override experiment names")
    return parser.parse_args()


def _manifest_path(cfg: Dict, split: str) -> Path:
    data_root = Path(cfg["paths"]["data_root"])
    if cfg["dataset"]["kind"] == "smoke":
        return data_root / "smoke" / "manifests" / f"{split}.jsonl"
    return data_root / "manifests" / f"{split}.jsonl"


def _build_loader(
    manifest_path: Path,
    tokenizer: Tokenizer,
    cfg: Dict,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    ds = ASRDataset(
        manifest_path=manifest_path,
        tokenizer=tokenizer,
        sample_rate=int(cfg["audio"]["sample_rate"]),
    )
    train_cfg = cfg["training"]
    return DataLoader(
        ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=shuffle,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=bool(train_cfg.get("pin_memory", True)),
        collate_fn=collate_batch,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )


def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    tokenizer: Tokenizer,
    device: torch.device,
    decode_cfg: Dict,
) -> Dict[str, float]:
    model.eval()
    references: List[str] = []
    hypotheses: List[str] = []

    strategy = decode_cfg.get("strategy", "greedy")
    beam_size = int(decode_cfg.get("beam_size", 8))

    with torch.no_grad():
        for batch in loader:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)

            logits, out_lengths = model(waveforms, waveform_lengths)
            log_probs = ctc_log_probs(logits)

            hyps = decode_batch(
                log_probs=log_probs.cpu(),
                lengths=out_lengths.cpu(),
                tokenizer=tokenizer,
                strategy=strategy,
                beam_size=beam_size,
            )
            references.extend(batch["texts"])
            hypotheses.extend(hyps)

    metrics = summarize_split_metrics(references=references, hypotheses=hypotheses)
    return metrics


def _build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict, total_steps: int):
    warmup_steps = int(cfg["training"].get("warmup_steps", 0))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-6, float(step + 1) / float(warmup_steps))
        if total_steps <= warmup_steps:
            return 1.0
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_experiment(cfg: Dict, experiment_name: str, tokenizer: Tokenizer) -> Dict:
    exp_cfg = cfg["experiments"][experiment_name]
    train_cfg = cfg["training"]

    seed = int(train_cfg["seed"])
    set_seed(seed, deterministic=bool(train_cfg.get("deterministic", True)))
    device = resolve_device(train_cfg.get("device", "auto"))

    model = build_model(cfg["audio"], exp_cfg, vocab_size=tokenizer.vocab_size).to(device)

    train_split = cfg["dataset"]["train_split"]
    dev_splits = cfg["dataset"]["dev_splits"]

    train_loader = _build_loader(_manifest_path(cfg, train_split), tokenizer, cfg, shuffle=True, seed=seed)
    dev_loaders = {
        split: _build_loader(_manifest_path(cfg, split), tokenizer, cfg, shuffle=False, seed=seed)
        for split in dev_splits
    }

    ctc_loss = torch.nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * int(train_cfg["epochs"])
    scheduler = _build_scheduler(optimizer, cfg, total_steps=total_steps)

    amp_enabled = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    ema = EMA(model, decay=ema_decay) if ema_decay > 0 else None

    checkpoints_root = ensure_dir(Path(cfg["paths"]["checkpoints_dir"]) / experiment_name)
    best_ckpt_path = checkpoints_root / "best.pt"
    last_ckpt_path = checkpoints_root / "last.pt"

    best_metric = float("inf")
    best_epoch = -1

    specaug_scheduler = SpecAugmentScheduler(cfg["specaugment"])
    specaug_mode = exp_cfg.get("specaugment_schedule", "curriculum")

    throughput = ThroughputTimer()
    throughput.start()
    train_start = time.perf_counter()

    global_step = 0
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"{experiment_name} epoch {epoch}", leave=False)
        for batch in pbar:
            waveforms = batch["waveforms"].to(device)
            waveform_lengths = batch["waveform_lengths"].to(device)
            tokens = batch["tokens"].to(device)
            token_lengths = batch["token_lengths"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits, out_lengths = model(
                    waveforms,
                    waveform_lengths,
                    training_epoch=epoch,
                    specaugment_scheduler=specaug_scheduler,
                    specaugment_schedule=specaug_mode,
                )
                log_probs = ctc_log_probs(logits)
                valid = out_lengths > token_lengths
                if valid.sum() == 0:
                    continue
                if not bool(valid.all()):
                    log_probs = log_probs[valid]
                    out_lengths = out_lengths[valid]
                    tokens = tokens[valid]
                    token_lengths = token_lengths[valid]

                targets = flatten_targets(tokens, token_lengths)
                loss = ctc_loss(
                    log_probs.transpose(0, 1),
                    targets,
                    out_lengths,
                    token_lengths,
                )

            scaler.scale(loss).backward()
            if not torch.isfinite(loss.detach()):
                optimizer.zero_grad(set_to_none=True)
                continue

            grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                scheduler.step()

            if ema is not None:
                ema.update(model)

            loss_value = float(loss.detach().cpu().item())
            running_loss += loss_value
            num_batches += 1
            global_step += 1

            throughput.add_tokens(int(token_lengths.sum().item()))
            pbar.set_postfix(loss=f"{loss_value:.4f}")

        if ema is not None:
            ema.apply_shadow(model)

        dev_metrics: Dict[str, Dict[str, float]] = {}
        for split, loader in dev_loaders.items():
            dev_metrics[split] = evaluate_split(
                model=model,
                loader=loader,
                tokenizer=tokenizer,
                device=device,
                decode_cfg=exp_cfg.get("decoding", {"strategy": "greedy"}),
            )

        if ema is not None:
            ema.restore(model)

        tracked_split = cfg["training"].get("checkpoint_split", "dev-other")
        if tracked_split in dev_metrics:
            monitored = dev_metrics[tracked_split]["wer"]
        else:
            first_split = next(iter(dev_metrics.keys()))
            monitored = dev_metrics[first_split]["wer"]

        epoch_metrics = {
            "train_loss": running_loss / max(1, num_batches),
            "dev": dev_metrics,
            "tokens_per_sec": throughput.tokens_per_sec(),
            "lr": scheduler.get_last_lr()[0],
        }

        save_checkpoint(
            path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            best_metric=best_metric,
            metrics=epoch_metrics,
            config=clone_config(cfg),
        )

        if monitored < best_metric:
            best_metric = monitored
            best_epoch = epoch
            save_checkpoint(
                path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_metric=best_metric,
                metrics=epoch_metrics,
                config=clone_config(cfg),
            )

    train_seconds = time.perf_counter() - train_start
    gpu_count = max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)

    summary = {
        "experiment": experiment_name,
        "description": exp_cfg.get("description", ""),
        "best_epoch": best_epoch,
        "best_metric_dev_wer": best_metric,
        "tokens_per_sec": throughput.tokens_per_sec(),
        "train_seconds": train_seconds,
        "gpu_hours": (train_seconds * gpu_count) / 3600.0,
        "checkpoint": str(best_ckpt_path),
    }

    summary_path = checkpoints_root / "train_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    tokenizer = Tokenizer.load(cfg["paths"]["tokenizer_path"])

    if args.experiments:
        experiments = args.experiments
    else:
        experiments = cfg["runner"]["train_experiments"]

    summaries = []
    for exp in experiments:
        if exp not in cfg["experiments"]:
            raise KeyError(f"Experiment '{exp}' not found in config")
        summary = train_experiment(cfg, exp, tokenizer)
        summaries.append(summary)
        print(f"Finished {exp}: best dev WER={summary['best_metric_dev_wer']:.4f}")

    out_path = Path(cfg["paths"]["artifacts_dir"]) / "train_summaries.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"Training summaries saved to {out_path}")


if __name__ == "__main__":
    main()
