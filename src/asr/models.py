from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


@dataclass
class SpecAugmentParams:
    time_masks: int
    time_mask_width: int
    freq_masks: int
    freq_mask_width: int


class SpecAugmentScheduler:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def params_for_epoch(self, epoch: int, schedule: str) -> SpecAugmentParams:
        if schedule == "fixed":
            fixed = self.cfg["fixed"]
            return SpecAugmentParams(
                time_masks=int(fixed["time_masks"]),
                time_mask_width=int(fixed["time_mask_width"]),
                freq_masks=int(fixed["freq_masks"]),
                freq_mask_width=int(fixed["freq_mask_width"]),
            )

        curriculum = self.cfg["curriculum"]
        start_epoch = int(curriculum["start_epoch"])
        end_epoch = int(curriculum["end_epoch"])
        if end_epoch <= start_epoch:
            scale = 1.0
        else:
            scale = max(0.0, min(1.0, (epoch - start_epoch) / float(end_epoch - start_epoch)))

        def interp(a: int, b: int) -> int:
            return max(1, int(round(a + (b - a) * scale)))

        return SpecAugmentParams(
            time_masks=interp(int(curriculum["min_time_masks"]), int(curriculum["max_time_masks"])),
            time_mask_width=interp(int(curriculum["min_time_mask_width"]), int(curriculum["max_time_mask_width"])),
            freq_masks=interp(int(curriculum["min_freq_masks"]), int(curriculum["max_freq_masks"])),
            freq_mask_width=interp(int(curriculum["min_freq_mask_width"]), int(curriculum["max_freq_mask_width"])),
        )


def apply_specaugment(features: torch.Tensor, params: SpecAugmentParams) -> torch.Tensor:
    # features: [B, T, F]
    out = features
    for _ in range(params.time_masks):
        out = torchaudio.functional.mask_along_axis(
            out,
            mask_param=params.time_mask_width,
            mask_value=0.0,
            axis=1,
        )
    for _ in range(params.freq_masks):
        out = torchaudio.functional.mask_along_axis(
            out,
            mask_param=params.freq_mask_width,
            mask_value=0.0,
            axis=2,
        )
    return out


class LogMelFrontend(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        self.sample_rate = int(cfg["sample_rate"])
        self.n_fft = int(cfg["n_fft"])
        self.win_length = int(cfg["win_length"])
        self.hop_length = int(cfg["hop_length"])
        self.n_mels = int(cfg["n_mels"])

        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            center=True,
            power=2.0,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power")

    def output_lengths(self, waveform_lengths: torch.Tensor) -> torch.Tensor:
        lengths = torch.div(waveform_lengths, self.hop_length, rounding_mode="floor") + 1
        return torch.clamp(lengths, min=1)

    def forward(self, waveforms: torch.Tensor, waveform_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.melspec(waveforms)  # [B, F, T]
        x = self.db(x)
        x = torch.nan_to_num(x, nan=0.0, neginf=-80.0, posinf=80.0)
        x = x.transpose(1, 2).contiguous()  # [B, T, F]
        lengths = self.output_lengths(waveform_lengths)
        return x, lengths


class DeepSpeech2CTC(nn.Module):
    def __init__(self, audio_cfg: Dict, model_cfg: Dict, vocab_size: int):
        super().__init__()
        self.frontend = LogMelFrontend(audio_cfg)
        conv_channels = int(model_cfg.get("conv_channels", 32))
        hidden_size = int(model_cfg.get("hidden_size", 512))
        num_layers = int(model_cfg.get("num_layers", 5))
        dropout = float(model_cfg.get("dropout", 0.1))

        self.conv = nn.Sequential(
            nn.Conv2d(1, conv_channels, kernel_size=(11, 11), stride=(2, 2), padding=(5, 5)),
            nn.BatchNorm2d(conv_channels),
            nn.Hardtanh(0.0, 20.0),
            nn.Conv2d(conv_channels, conv_channels, kernel_size=(11, 11), stride=(1, 2), padding=(5, 5)),
            nn.BatchNorm2d(conv_channels),
            nn.Hardtanh(0.0, 20.0),
        )

        freq_after_conv = self._conv_out_len(
            self._conv_out_len(self.frontend.n_mels, kernel=11, stride=2, padding=5),
            kernel=11,
            stride=2,
            padding=5,
        )
        rnn_input_size = conv_channels * freq_after_conv

        self.rnn = nn.LSTM(
            input_size=rnn_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    @staticmethod
    def _conv_out_len(length: int | torch.Tensor, kernel: int, stride: int, padding: int) -> int | torch.Tensor:
        return ((length + 2 * padding - (kernel - 1) - 1) // stride) + 1

    def _time_after_conv(self, lengths: torch.Tensor) -> torch.Tensor:
        out = self._conv_out_len(lengths, kernel=11, stride=2, padding=5)
        out = self._conv_out_len(out, kernel=11, stride=1, padding=5)
        return torch.clamp(out, min=1)

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        *,
        training_epoch: Optional[int] = None,
        specaugment_scheduler: Optional[SpecAugmentScheduler] = None,
        specaugment_schedule: str = "curriculum",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features, feature_lengths = self.frontend(waveforms, waveform_lengths)

        if self.training and specaugment_scheduler is not None and training_epoch is not None:
            params = specaugment_scheduler.params_for_epoch(training_epoch, schedule=specaugment_schedule)
            features = apply_specaugment(features, params)

        x = features.unsqueeze(1)  # [B, 1, T, F]
        x = self.conv(x)
        bsz, ch, time_steps, freq = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(bsz, time_steps, ch * freq)

        out_lengths = self._time_after_conv(feature_lengths)
        x, _ = self.rnn(x)
        logits = self.classifier(x)
        return logits, out_lengths


class ConformerCTC(nn.Module):
    def __init__(self, audio_cfg: Dict, model_cfg: Dict, vocab_size: int, self_conditioning: bool):
        super().__init__()
        self.frontend = LogMelFrontend(audio_cfg)

        input_dim = int(self.frontend.n_mels)
        encoder_dim = int(model_cfg.get("encoder_dim", 512))
        num_heads = int(model_cfg.get("num_heads", 8))
        ffn_dim = int(model_cfg.get("ffn_dim", encoder_dim * 4))
        num_layers = int(model_cfg.get("num_layers", 12))
        dropout = float(model_cfg.get("dropout", 0.1))

        self.input_proj = nn.Linear(input_dim, encoder_dim)
        self.encoder = torchaudio.models.Conformer(
            input_dim=encoder_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=int(model_cfg.get("depthwise_conv_kernel_size", 31)),
            dropout=dropout,
            use_group_norm=bool(model_cfg.get("use_group_norm", False)),
            convolution_first=bool(model_cfg.get("convolution_first", False)),
        )

        self.self_conditioning = self_conditioning
        self.pre_ctc = nn.Linear(encoder_dim, vocab_size)
        self.cond_proj = nn.Linear(vocab_size, encoder_dim) if self_conditioning else None
        self.classifier = nn.Linear(encoder_dim, vocab_size)

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        *,
        training_epoch: Optional[int] = None,
        specaugment_scheduler: Optional[SpecAugmentScheduler] = None,
        specaugment_schedule: str = "curriculum",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features, feature_lengths = self.frontend(waveforms, waveform_lengths)

        if self.training and specaugment_scheduler is not None and training_epoch is not None:
            params = specaugment_scheduler.params_for_epoch(training_epoch, schedule=specaugment_schedule)
            features = apply_specaugment(features, params)

        x = self.input_proj(features)
        x, out_lengths = self.encoder(x, feature_lengths)

        if self.self_conditioning:
            aux_logits = self.pre_ctc(x)
            posteriors = torch.softmax(aux_logits, dim=-1)
            x = x + self.cond_proj(posteriors)

        logits = self.classifier(x)
        return logits, out_lengths


def build_model(audio_cfg: Dict, experiment_cfg: Dict, vocab_size: int) -> nn.Module:
    model_cfg = experiment_cfg["model"]
    model_type = model_cfg["type"]
    if model_type == "deepspeech2":
        return DeepSpeech2CTC(audio_cfg=audio_cfg, model_cfg=model_cfg, vocab_size=vocab_size)
    if model_type == "conformer":
        return ConformerCTC(
            audio_cfg=audio_cfg,
            model_cfg=model_cfg,
            vocab_size=vocab_size,
            self_conditioning=bool(experiment_cfg.get("self_conditioning", False)),
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def ctc_log_probs(logits: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits, dim=-1)
