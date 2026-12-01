"""synth.py — синтез эталонной речи и аддитивного фона 50 Гц.

Модель речи повторяет ex10: сумма 19 гармоник с амплитудами 1/k,
огибающая hanning^0.3, паузы и шум 0.005.  Фон — сумма синусоид
50, 100, …, 500 Гц со случайными фазами (seed фиксирован), нормированная
по RMS.  Уровень фона задаётся в дБ относительно RMS чистого сигнала.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import audioutils as au

FS_DEFAULT = 16_000
SEED_SPEECH = 10
SEED_HUM = 19
F0_HUM = 50.0
N_HARMONICS = 10

# Расширенный план: пять слогов с разными F0 и паузами (около 4.15 с).
PLAN: tuple[tuple[float, float], ...] = (
    (0.0, 0.30), (120.0, 0.50), (0.0, 0.25), (150.0, 0.45),
    (0.0, 0.30), (180.0, 0.55), (0.0, 0.30), (130.0, 0.50),
    (0.0, 0.25), (160.0, 0.45), (0.0, 0.30),
)


@dataclass
class HumInfo:
    """Параметры добавленного фона."""

    f0: float
    n_harmonics: int
    level_db: float
    hum_rms: float
    speech_rms: float
    peak: float
    clipped: bool


def synthesize_speech(fs: int = FS_DEFAULT, plan: tuple[tuple[float, float], ...] = PLAN,
                      seed: int = SEED_SPEECH, peak_db: float = -6.0) -> np.ndarray:
    """Синтезирует псевдоречь по плану (F0, длительность) с пиком peak_db."""
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    for f0, duration in plan:
        n = int(round(duration * fs))
        t = np.arange(n, dtype=np.float64) / fs
        if f0 <= 0.0:
            parts.append(np.zeros(n))                 # пауза
            continue
        harmonics = np.zeros(n)
        for k in range(1, 20):
            harmonics += np.sin(2.0 * np.pi * k * f0 * t) / k
        envelope = np.hanning(n) ** 0.3               # мягкие атака и затухание
        parts.append(harmonics * envelope)
    voice = np.concatenate(parts)
    voice += 0.005 * rng.standard_normal(voice.size)  # шумовая составляющая
    voice *= 10.0 ** (peak_db / 20.0) / np.max(np.abs(voice))
    return voice


def hum_wave(fs: int, n: int, f0: float = F0_HUM,
             n_harmonics: int = N_HARMONICS, seed: int = SEED_HUM) -> np.ndarray:
    """Синтезирует фон 50 Гц с гармониками; RMS результата равна 1.0."""
    if f0 <= 0.0:
        raise ValueError("f0 должно быть положительным")
    if n_harmonics < 1:
        raise ValueError("n_harmonics должно быть ≥ 1")
    if f0 * n_harmonics >= fs / 2.0:
        raise ValueError(
            f"гармоника {f0 * n_harmonics:.1f} Гц выше Найквиста {fs / 2:.1f} Гц")
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    phases = rng.uniform(0.0, 2.0 * np.pi, n_harmonics)
    h = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        h += np.sin(2.0 * np.pi * k * f0 * t + phases[k - 1])
    return h / max(au.rms(h), 1e-12)


def add_hum(clean: np.ndarray, fs: int, level_db: float = -10.0,
            f0: float = F0_HUM, n_harmonics: int = N_HARMONICS,
            seed: int = SEED_HUM) -> tuple[np.ndarray, np.ndarray, HumInfo]:
    """Добавляет фон с заданным уровнем в дБ относительно RMS чистого сигнала.

    Возвращает (смесь, добавленный фон, параметры).  Если смесь превышает
    ровно 0.99, оба сигнала масштабируются, чтобы избежать клиппинга;
    фактический уровень при этом сохраняется.
    """
    clean = np.asarray(clean, dtype=np.float64)
    h = hum_wave(fs, clean.size, f0=f0, n_harmonics=n_harmonics, seed=seed)
    speech_rms = au.rms(clean)
    target_rms = speech_rms * 10.0 ** (level_db / 20.0)
    h *= target_rms
    mix = clean + h
    peak = float(np.max(np.abs(mix)))
    clipped = False
    if peak > 0.99:                                  # запас по уровню
        gain = 0.99 / peak
        mix *= gain
        h *= gain
        clean = clean * gain
        clipped = True
        print(f"  ПРЕДУПРЕЖДЕНИЕ: смесь масштабирована на {20 * np.log10(gain):.2f} дБ "
              f"(пик {peak:.3f})")
    info = HumInfo(f0=f0, n_harmonics=n_harmonics, level_db=level_db,
                   hum_rms=au.rms(h), speech_rms=au.rms(clean),
                   peak=float(np.max(np.abs(mix))), clipped=clipped)
    return mix, h, info


def _save_pcm16(path: Path, x: np.ndarray, fs: int) -> None:
    """Сохраняет сигнал в PCM WAV через scipy с предварительным clip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(x, -1.0, 1.0)
    wavfile.write(path, fs, np.rint(x * 32767.0).astype(np.int16))


def make_demo_dataset(data_dir: str | Path = "data", *, fs: int = FS_DEFAULT,
                      level_db: float = 0.0) -> dict[str, Path]:
    """Создаёт synth/real пары clean+hum для частей А, Б и В.

    Возвращает словарь путей.  Реальная речь берётся из data/real_speech.wav
    (Open Speech Repository), синтетическая — из модели выше.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    synth_clean = synthesize_speech(fs=fs)
    synth_path = data_dir / "synth_speech_clean.wav"
    _save_pcm16(synth_path, synth_clean, fs)
    paths["synth_clean"] = synth_path

    synth_mix, _, info = add_hum(synth_clean, fs, level_db=level_db)
    synth_hum_path = data_dir / "synth_speech_hum.wav"
    _save_pcm16(synth_hum_path, synth_mix, fs)
    paths["synth_hum"] = synth_hum_path

    real_path = data_dir / "real_speech.wav"
    if real_path.exists():
        fs_real, real = wavfile.read(real_path)
        if real.ndim == 2:
            real = real.mean(axis=1)
        real = real.astype(np.float64) / np.iinfo(real.dtype).max
        real_clean_path = data_dir / "real_speech_clean.wav"
        _save_pcm16(real_clean_path, real, int(fs_real))
        paths["real_clean"] = real_clean_path
        real_mix, _, info_real = add_hum(real, int(fs_real), level_db=level_db)
        real_hum_path = data_dir / "real_speech_hum.wav"
        _save_pcm16(real_hum_path, real_mix, int(fs_real))
        paths["real_hum"] = real_hum_path
    else:
        print(f"  ПРЕДУПРЕЖДЕНИЕ: {real_path} не найден; реальная пара пропущена")

    print(f"  synth clean: peak={20 * np.log10(np.max(np.abs(synth_clean))):.1f} дБFS, "
          f"RMS={20 * np.log10(max(au.rms(synth_clean), 1e-12)):.1f} дБFS")
    print(f"  фон: {info.n_harmonics} гармоник 50…{info.f0 * info.n_harmonics:.0f} Гц, "
          f"уровень {info.level_db:+.0f} дБ отн. RMS речи")
    return paths
