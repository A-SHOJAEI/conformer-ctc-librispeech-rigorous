#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from asr.config import dump_json, load_config
from asr.data import ASRDataset, collate_batch
from asr.decode import decode_batch
from asr.metrics import paired_bootstrap_wer, summarize_split_metrics
from asr.models import build_model, ctc_log_probs
from asr.reporting import render_report_markdown
from asr.reproducibility import make_generator, resolve_device, seed_worker, set_seed
from asr.tokenizer import Tokenizer
from asr.training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ASR experiments")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--experiments", nargs="*", default=None)
    return parser.parse_args()


def _manifest_path(cfg: Dict, split: str) -> Path:
    data_root = Path(cfg["paths"]["data_root"])
    if cfg["dataset"]["kind"] == "smoke":
        return data_root / "smoke" / "manifests" / f"{split}.jsonl"
    return data_root / "manifests" / f"{split}.jsonl"


def _build_loader(manifest_path: Path, tokenizer: Tokenizer, cfg: Dict, seed: int) -> DataLoader:
    ds = ASRDataset(
        manifest_path=manifest_path,
        tokenizer=tokenizer,
        sample_rate=int(cfg["audio"]["sample_rate"]),
    )
    return DataLoader(
        ds,
        batch_size=int(cfg["evaluation"].get("batch_size", cfg["training"]["batch_size"])),
        shuffle=False,
        num_workers=int(cfg["evaluation"].get("num_workers", cfg["training"]["num_workers"])),
        pin_memory=bool(cfg["training"].get("pin_memory", True)),
        collate_fn=collate_batch,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
    )


def evaluate_experiment(
    cfg: Dict,
    experiment_name: str,
    tokenizer: Tokenizer,
    device: torch.device,
    splits: List[str],
) -> Tuple[Dict, Dict[str, Dict[str, List[str]]]]:
    exp_cfg = cfg["experiments"][experiment_name]

    model = build_model(cfg["audio"], exp_cfg, vocab_size=tokenizer.vocab_size).to(device)
    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / experiment_name / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    ckpt = load_checkpoint(ckpt_path, model, map_location=str(device))
    model.eval()

    decode_cfg = exp_cfg.get("decoding", {"strategy": "greedy", "beam_size": 1})
    strategy = decode_cfg.get("strategy", "greedy")
    beam_size = int(decode_cfg.get("beam_size", 8))

    split_metrics: Dict[str, Dict] = {}
    raw_outputs: Dict[str, Dict[str, List[str]]] = {}

    for split in splits:
        loader = _build_loader(_manifest_path(cfg, split), tokenizer, cfg, seed=int(cfg["training"]["seed"]))

        references: List[str] = []
        hypotheses: List[str] = []
        per_utt_latency: List[float] = []
        total_audio_sec = 0.0
        total_infer_sec = 0.0

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"eval {experiment_name}:{split}", leave=False):
                waveforms = batch["waveforms"].to(device)
                waveform_lengths = batch["waveform_lengths"].to(device)
                durations = batch["duration_sec"].tolist()

                start = time.perf_counter()
                logits, out_lengths = model(waveforms, waveform_lengths)
                log_probs = ctc_log_probs(logits)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start

                bsz = waveforms.size(0)
                per_item = elapsed / max(1, bsz)
                per_utt_latency.extend([per_item] * bsz)
                total_infer_sec += elapsed
                total_audio_sec += float(sum(durations))

                hyps = decode_batch(
                    log_probs=log_probs.cpu(),
                    lengths=out_lengths.cpu(),
                    tokenizer=tokenizer,
                    strategy=strategy,
                    beam_size=beam_size,
                )

                references.extend(batch["texts"])
                hypotheses.extend(hyps)

        m = summarize_split_metrics(references, hypotheses)
        m["rtf"] = total_infer_sec / max(1e-6, total_audio_sec)
        m["p95_latency_sec"] = float(np.percentile(np.asarray(per_utt_latency), 95)) if per_utt_latency else 0.0
        m["decode_strategy"] = strategy
        m["beam_size"] = beam_size

        split_metrics[split] = m
        raw_outputs[split] = {"references": references, "hypotheses": hypotheses}

    result = {
        "experiment": experiment_name,
        "description": exp_cfg.get("description", ""),
        "checkpoint": str(ckpt_path),
        "trained_best_epoch": ckpt.get("epoch", -1),
        "metrics": split_metrics,
    }

    summary_path = Path(cfg["paths"]["checkpoints_dir"]) / experiment_name / "train_summary.json"
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            train_summary = json.load(f)
        result["efficiency"] = {
            "tokens_per_sec": train_summary.get("tokens_per_sec", 0.0),
            "gpu_hours": train_summary.get("gpu_hours", 0.0),
        }

    return result, raw_outputs


def compute_significance(
    cfg: Dict,
    outputs_by_exp: Dict[str, Dict[str, Dict[str, List[str]]]],
) -> List[Dict]:
    pairs = cfg["evaluation"].get("significance_pairs", [])
    out: List[Dict] = []

    for pair in pairs:
        better = pair["better"]
        worse = pair["worse"]
        label = pair.get("label", f"{better} vs {worse}")
        splits = pair.get("splits", cfg["dataset"]["test_splits"])
        if better not in outputs_by_exp or worse not in outputs_by_exp:
            continue

        for split in splits:
            if split not in outputs_by_exp[better] or split not in outputs_by_exp[worse]:
                continue
            ref = outputs_by_exp[better][split]["references"]
            hyp_better = outputs_by_exp[better][split]["hypotheses"]
            hyp_worse = outputs_by_exp[worse][split]["hypotheses"]
            bt = paired_bootstrap_wer(
                references=ref,
                hyp_a=hyp_better,
                hyp_b=hyp_worse,
                n_samples=int(cfg["evaluation"].get("bootstrap_samples", 1000)),
                seed=int(cfg["training"]["seed"]),
            )
            out.append(
                {
                    "comparison": label,
                    "split": split,
                    "mean_wer_diff_worse_minus_better": bt.mean_diff,
                    "ci95": [bt.ci_low, bt.ci_high],
                    "p_value": bt.p_value,
                }
            )

    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["training"]["seed"]), deterministic=bool(cfg["training"].get("deterministic", True)))

    tokenizer = Tokenizer.load(cfg["paths"]["tokenizer_path"])
    device = resolve_device(cfg["training"].get("device", "auto"))

    if args.experiments:
        experiments = args.experiments
    else:
        experiments = cfg["runner"]["eval_experiments"]

    test_splits = cfg["dataset"]["test_splits"]

    systems: List[Dict] = []
    raw_outputs: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
    for exp in experiments:
        result, outs = evaluate_experiment(cfg, exp, tokenizer, device, test_splits)
        systems.append(result)
        raw_outputs[exp] = outs
        print(f"Evaluated {exp}")

    significance = compute_significance(cfg, raw_outputs)

    results_payload = {
        "title": cfg["project"]["title"],
        "research_question": cfg["project"]["research_question"],
        "dataset": cfg["dataset"],
        "systems": systems,
        "significance": significance,
        "artifacts_generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    results_path = artifacts_dir / "results.json"
    dump_json(results_payload, results_path)

    report_path = artifacts_dir / "report.md"
    report_text = render_report_markdown(results_payload)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"Wrote results: {results_path}")
    print(f"Wrote report: {report_path}")


if __name__ == "__main__":
    main()
