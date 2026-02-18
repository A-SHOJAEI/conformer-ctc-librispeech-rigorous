from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import sentencepiece as spm

from asr.text import normalize_text


@dataclass
class TokenizerConfig:
    tokenizer_type: str = "char"
    vocab_size: int = 1024


class Tokenizer:
    def __init__(self, token_to_id: Dict[str, int], tokenizer_type: str = "char", sp_model: str | None = None):
        self.token_to_id = token_to_id
        self.id_to_token = {v: k for k, v in token_to_id.items()}
        self.tokenizer_type = tokenizer_type
        self.sp_model = sp_model
        self.sp_processor = None
        if tokenizer_type == "sentencepiece":
            if sp_model is None:
                raise ValueError("sp_model must be provided for sentencepiece tokenizer")
            self.sp_processor = spm.SentencePieceProcessor(model_file=sp_model)

        self.blank_id = self.token_to_id["<blk>"]
        self.unk_id = self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str) -> List[int]:
        norm = normalize_text(text)
        if self.tokenizer_type == "sentencepiece":
            assert self.sp_processor is not None
            pieces = self.sp_processor.encode(norm, out_type=int)
            return [p + 2 for p in pieces]

        ids: List[int] = []
        for ch in norm:
            if ch == " ":
                tok = "<sp>"
            else:
                tok = ch
            ids.append(self.token_to_id.get(tok, self.unk_id))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        if self.tokenizer_type == "sentencepiece":
            assert self.sp_processor is not None
            adjusted = [int(i) - 2 for i in ids if int(i) >= 2]
            return self.sp_processor.decode(adjusted)

        chars: List[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<unk>")
            if tok in {"<blk>", "<unk>"}:
                continue
            chars.append(" " if tok == "<sp>" else tok)
        return "".join(chars).strip()

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_type": self.tokenizer_type,
            "token_to_id": self.token_to_id,
            "sp_model": self.sp_model,
        }
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            token_to_id=payload["token_to_id"],
            tokenizer_type=payload["tokenizer_type"],
            sp_model=payload.get("sp_model"),
        )



def _build_char_tokenizer(texts: Iterable[str]) -> Tokenizer:
    charset = sorted({ch for text in texts for ch in normalize_text(text) if ch != " "})
    token_to_id = {"<blk>": 0, "<unk>": 1, "<sp>": 2}
    for ch in charset:
        if ch not in token_to_id:
            token_to_id[ch] = len(token_to_id)
    return Tokenizer(token_to_id=token_to_id, tokenizer_type="char")


def _build_sentencepiece_tokenizer(texts: Iterable[str], out_dir: Path, vocab_size: int) -> Tokenizer:
    out_dir.mkdir(parents=True, exist_ok=True)
    text_path = out_dir / "spm_train.txt"
    with text_path.open("w", encoding="utf-8") as f:
        for text in texts:
            f.write(normalize_text(text) + "\n")

    model_prefix = str(out_dir / "spm")
    spm.SentencePieceTrainer.Train(
        input=str(text_path),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="unigram",
        character_coverage=1.0,
        bos_id=-1,
        eos_id=-1,
        unk_id=0,
        pad_id=-1,
        shuffle_input_sentence=False,
    )

    sp_model_path = out_dir / "spm.model"
    processor = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    token_to_id = {"<blk>": 0, "<unk>": 1}
    for piece_id in range(processor.get_piece_size()):
        piece = processor.id_to_piece(piece_id)
        token_to_id[piece] = piece_id + 2

    return Tokenizer(token_to_id=token_to_id, tokenizer_type="sentencepiece", sp_model=str(sp_model_path))


def build_tokenizer(texts: Iterable[str], cfg: dict, out_dir: str | Path) -> Tokenizer:
    tokenizer_type = cfg.get("type", "char")
    if tokenizer_type == "char":
        return _build_char_tokenizer(texts)
    if tokenizer_type == "sentencepiece":
        vocab_size = int(cfg.get("vocab_size", 1024))
        return _build_sentencepiece_tokenizer(texts=texts, out_dir=Path(out_dir), vocab_size=vocab_size)
    raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}")
