from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tarfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import requests
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

from asr.text import normalize_text
from asr.tokenizer import Tokenizer, build_tokenizer


@dataclass
class ManifestEntry:
    utt_id: str
    audio_filepath: str
    text: str
    duration_sec: float
    split: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "id": self.utt_id,
                "audio_filepath": self.audio_filepath,
                "text": self.text,
                "duration_sec": self.duration_sec,
                "split": self.split,
            },
            ensure_ascii=False,
        )


LIBRISPEECH_SPLIT_TO_ARCHIVE = {
    "train-clean-100": "train-clean-100.tar.gz",
    "train-clean-360": "train-clean-360.tar.gz",
    "train-other-500": "train-other-500.tar.gz",
    "dev-clean": "dev-clean.tar.gz",
    "dev-other": "dev-other.tar.gz",
    "test-clean": "test-clean.tar.gz",
    "test-other": "test-other.tar.gz",
}


def _parse_md5_listing(text: str) -> Dict[str, str]:
    checksums: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        md5 = parts[0]
        filename = parts[-1]
        checksums[filename] = md5
    return checksums


def fetch_openslr_checksums(checksum_url: str, timeout_sec: int = 30) -> Dict[str, str]:
    try:
        resp = requests.get(checksum_url, timeout=timeout_sec)
        resp.raise_for_status()
    except requests.RequestException:
        return {}
    return _parse_md5_listing(resp.text)


def md5sum(path: str | Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(block_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: str | Path, chunk_size: int = 1024 * 1024, timeout_sec: int = 30) -> None:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")

    with requests.get(url, stream=True, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with tmp_path.open("wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=f"Downloading {dst_path.name}",
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                pbar.update(len(chunk))

    tmp_path.replace(dst_path)


def _is_within_directory(directory: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def safe_extract_tar(tar_path: str | Path, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = output_path / member.name
            if not _is_within_directory(output_path, member_path):
                raise RuntimeError(f"Unsafe archive member path: {member.name}")
        tar.extractall(path=output_path)


def _read_transcript_file(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first_space = line.find(" ")
            if first_space < 0:
                continue
            utt = line[:first_space]
            txt = line[first_space + 1 :]
            mapping[utt] = normalize_text(txt)
    return mapping


def build_librispeech_manifest(librispeech_root: str | Path, split: str, out_path: str | Path) -> int:
    split_root = Path(librispeech_root) / "LibriSpeech" / split
    if not split_root.exists():
        raise FileNotFoundError(f"Missing split directory: {split_root}")

    entries: List[ManifestEntry] = []
    transcript_files = sorted(split_root.glob("*/*/*.trans.txt"))

    for trans_file in transcript_files:
        transcript_map = _read_transcript_file(trans_file)
        for utt_id, text in transcript_map.items():
            flac_path = trans_file.parent / f"{utt_id}.flac"
            if not flac_path.exists():
                continue
            info = sf.info(str(flac_path))
            duration = float(info.frames) / float(info.samplerate)
            entries.append(
                ManifestEntry(
                    utt_id=utt_id,
                    audio_filepath=str(flac_path.resolve()),
                    text=text,
                    duration_sec=duration,
                    split=split,
                )
            )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for entry in sorted(entries, key=lambda x: x.utt_id):
            f.write(entry.to_json() + "\n")
    return len(entries)


def _sine_wave(freq_hz: float, sample_rate: int, seconds: float) -> np.ndarray:
    t = np.linspace(0.0, seconds, int(sample_rate * seconds), endpoint=False)
    return 0.1 * np.sin(2.0 * np.pi * freq_hz * t)


def _write_wav(path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(waveform * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def generate_smoke_dataset(root: str | Path, sample_rate: int, seed: int = 1337) -> Dict[str, Path]:
    rng = random.Random(seed)
    root_path = Path(root)
    audio_root = root_path / "audio"
    manifest_root = root_path / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)

    split_specs = {
        "train": 20,
        "dev-clean": 6,
        "dev-other": 6,
        "test-clean": 6,
        "test-other": 6,
    }
    vocabulary = [
        "THE QUICK BROWN FOX",
        "JUMPS OVER LAZY DOG",
        "SPEECH RECOGNITION PIPELINE",
        "SELF CONDITIONED CONFORMER",
        "CTC TRAINING WITH AUGMENTATION",
        "ROBUST ASR EVALUATION",
        "DEEPSPEECH BASELINE MODEL",
        "LIBRISPEECH SMOKE DATA",
    ]

    manifests: Dict[str, Path] = {}
    for split, count in split_specs.items():
        entries: List[ManifestEntry] = []
        for idx in range(count):
            utt_id = f"{split.replace('-', '_')}_{idx:04d}"
            seconds = rng.uniform(0.8, 1.8)
            freq = rng.uniform(120.0, 600.0)
            text = normalize_text(rng.choice(vocabulary))

            waveform = _sine_wave(freq_hz=freq, sample_rate=sample_rate, seconds=seconds)
            out_audio = audio_root / split / f"{utt_id}.wav"
            _write_wav(out_audio, waveform, sample_rate)

            entries.append(
                ManifestEntry(
                    utt_id=utt_id,
                    audio_filepath=str(out_audio.resolve()),
                    text=text,
                    duration_sec=float(seconds),
                    split=split,
                )
            )

        manifest_path = manifest_root / f"{split}.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for entry in entries:
                f.write(entry.to_json() + "\n")
        manifests[split] = manifest_path

    return manifests


def read_manifest(path: str | Path) -> List[ManifestEntry]:
    entries: List[ManifestEntry] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            entries.append(
                ManifestEntry(
                    utt_id=raw["id"],
                    audio_filepath=raw["audio_filepath"],
                    text=raw["text"],
                    duration_sec=float(raw["duration_sec"]),
                    split=raw["split"],
                )
            )
    return entries


class ASRDataset(Dataset):
    def __init__(self, manifest_path: str | Path, tokenizer: Tokenizer, sample_rate: int):
        self.entries = read_manifest(manifest_path)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        audio_np, sr = sf.read(entry.audio_filepath, dtype="float32", always_2d=False)
        if audio_np.ndim == 2:
            audio_np = audio_np.mean(axis=1)
        waveform = torch.from_numpy(audio_np)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)

        token_ids = self.tokenizer.encode(entry.text)
        if len(token_ids) == 0:
            token_ids = [self.tokenizer.unk_id]

        return {
            "id": entry.utt_id,
            "waveform": waveform,
            "waveform_length": torch.tensor(waveform.numel(), dtype=torch.long),
            "tokens": torch.tensor(token_ids, dtype=torch.long),
            "token_length": torch.tensor(len(token_ids), dtype=torch.long),
            "text": entry.text,
            "duration_sec": torch.tensor(entry.duration_sec, dtype=torch.float32),
        }


def collate_batch(batch: List[dict]) -> dict:
    waveforms = [item["waveform"] for item in batch]
    tokens = [item["tokens"] for item in batch]
    waveform_lengths = torch.stack([item["waveform_length"] for item in batch])
    token_lengths = torch.stack([item["token_length"] for item in batch])

    waveforms_padded = pad_sequence(waveforms, batch_first=True)
    tokens_padded = pad_sequence(tokens, batch_first=True, padding_value=0)

    return {
        "ids": [item["id"] for item in batch],
        "waveforms": waveforms_padded,
        "waveform_lengths": waveform_lengths,
        "tokens": tokens_padded,
        "token_lengths": token_lengths,
        "texts": [item["text"] for item in batch],
        "duration_sec": torch.stack([item["duration_sec"] for item in batch]),
    }


def _split_to_archive(split: str) -> str:
    if split not in LIBRISPEECH_SPLIT_TO_ARCHIVE:
        raise ValueError(f"Unsupported LibriSpeech split: {split}")
    return LIBRISPEECH_SPLIT_TO_ARCHIVE[split]


def prepare_librispeech(cfg: dict) -> Dict[str, Path]:
    ds_cfg = cfg["dataset"]["librispeech"]
    paths_cfg = cfg["paths"]
    data_root = Path(paths_cfg["data_root"])
    download_dir = data_root / "downloads"
    extract_dir = data_root / "raw"
    manifest_dir = data_root / "manifests"

    download_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    base_url = ds_cfg["base_url"].rstrip("/")
    splits = ds_cfg["splits"]
    checksum_url = ds_cfg.get("checksum_url")
    checksums: Dict[str, str] = {}
    if checksum_url:
        checksums = fetch_openslr_checksums(checksum_url)

    for split in splits:
        archive = _split_to_archive(split)
        url = f"{base_url}/{archive}"
        archive_path = download_dir / archive

        if not archive_path.exists():
            download_file(url, archive_path)

        expected_md5 = checksums.get(archive)
        if expected_md5:
            actual_md5 = md5sum(archive_path)
            if actual_md5 != expected_md5:
                raise RuntimeError(
                    f"Checksum mismatch for {archive}: expected {expected_md5}, got {actual_md5}."
                )

        split_dir = extract_dir / "LibriSpeech" / split
        if not split_dir.exists():
            safe_extract_tar(archive_path, extract_dir)

    manifests: Dict[str, Path] = {}
    for split in splits:
        out_manifest = manifest_dir / f"{split}.jsonl"
        build_librispeech_manifest(extract_dir, split, out_manifest)
        manifests[split] = out_manifest

    train_parts = ["train-clean-100", "train-clean-360", "train-other-500"]
    if all(part in manifests for part in train_parts):
        train_960 = manifest_dir / "train-960.jsonl"
        with train_960.open("w", encoding="utf-8") as out_f:
            for part in train_parts:
                with manifests[part].open("r", encoding="utf-8") as in_f:
                    for line in in_f:
                        out_f.write(line)
        manifests["train-960"] = train_960

    return manifests


def prepare_data(cfg: dict) -> Dict[str, Path]:
    dataset_kind = cfg["dataset"]["kind"]
    sample_rate = int(cfg["audio"]["sample_rate"])
    paths_cfg = cfg["paths"]

    if dataset_kind == "smoke":
        smoke_root = Path(paths_cfg["data_root"]) / "smoke"
        manifests = generate_smoke_dataset(
            root=smoke_root,
            sample_rate=sample_rate,
            seed=int(cfg["training"]["seed"]),
        )
    elif dataset_kind == "librispeech":
        manifests = prepare_librispeech(cfg)
    else:
        raise ValueError(f"Unsupported dataset kind: {dataset_kind}")

    train_manifest = manifests.get("train") or manifests.get("train-clean-100")
    if train_manifest is None:
        raise RuntimeError("Could not locate train manifest for tokenizer build.")

    texts = [e.text for e in read_manifest(train_manifest)]
    tokenizer_dir = Path(paths_cfg["tokenizer_dir"])
    tokenizer = build_tokenizer(texts=texts, cfg=cfg["tokenizer"], out_dir=tokenizer_dir)
    tokenizer_path = Path(paths_cfg["tokenizer_path"])
    tokenizer.save(tokenizer_path)

    return manifests


def flatten_targets(tokens: torch.Tensor, token_lengths: torch.Tensor) -> torch.Tensor:
    pieces = []
    for row, length in zip(tokens, token_lengths):
        pieces.append(row[: int(length.item())])
    return torch.cat(pieces, dim=0)


def sort_by_duration(entries: List[ManifestEntry]) -> List[ManifestEntry]:
    return sorted(entries, key=lambda e: e.duration_sec)


def estimate_num_frames(num_samples: int, hop_length: int) -> int:
    return int(math.ceil(num_samples / hop_length))
