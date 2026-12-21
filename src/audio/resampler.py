"""Shared anti-aliased audio downsampling helper (used by macOS and Windows adapters)."""

from __future__ import annotations

from fractions import Fraction
import numpy as np


def downsample_to_pcm16_mono(
    indata: np.ndarray,
    src_rate: int,
    dst_rate: int = 16000,
) -> bytes:
    """Convert float32/int16 multi-channel audio to 16kHz Mono int16 PCM with anti-aliasing."""
    if indata.ndim == 2 and indata.shape[1] > 1:
        mono = np.mean(indata.astype(np.float32), axis=1)
    else:
        mono = indata.reshape(-1).astype(np.float32)

    if src_rate != dst_rate:
        from scipy.signal import resample_poly

        ratio = Fraction(dst_rate, src_rate).limit_denominator(1000)
        mono = resample_poly(mono, up=ratio.numerator, down=ratio.denominator).astype(np.float32)

    if np.issubdtype(indata.dtype, np.floating):
        scaled = np.clip(mono * 32767.0, -32768.0, 32767.0)
    else:
        scaled = np.clip(mono, -32768.0, 32767.0)
    return scaled.astype("<i2").tobytes()
