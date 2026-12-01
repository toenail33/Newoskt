"""audioutils.py — вспомогательные функции: загрузка/сохранение, дБ, SNR, кадры.

Модуль намеренно не содержит бизнес-логики варианта: только низкоуровневые
операции, которые используют audioio.py, metrics.py, plots.py и processing.py.
Все функции имеют аннотации типов и docstring на русском языке.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")  # графики только сохраняются в файлы (headless)
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import spectrogram


def db(value: np.ndarray | float, floor: float = 1e-12) -> np.ndarray | float:
    """Переводит амплитуду в дБ: 20·lg(max(|value|, floor))."""
    return 20.0 * np.log10(np.maximum(np.abs(value), floor))


def rms(x: np.ndarray) -> float:
    """Среднеквадратичное значение сигнала."""
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def rms_db(x: np.ndarray, floor: float = 1e-12) -> float:
    """RMS в дБFS (0 дБFS соответствует амплитуде 1.0)."""
    return float(db(max(rms(x), floor)))


def snr_db(reference: np.ndarray, estimate: np.ndarray, margin: int = 0) -> float:
    """SNR по эталону: 10·lg(Σref² / Σerr²) с необязательным отступом от краёв.

    Параметр margin задаёт число отсчётов, исключаемых с каждого края
    (переходные процессы filtfilt/sosfiltfilt).
    """
    n = min(reference.size, estimate.size)
    ref = reference[margin:n - margin] if margin > 0 else reference[:n]
    est = estimate[margin:n - margin] if margin > 0 else estimate[:n]
    error = est - ref
    return float(10.0 * np.log10(np.sum(ref ** 2) / max(np.sum(error ** 2), 1e-30)))


def frames(x: np.ndarray, frame_len: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Нарезает сигнал на кадры без цикла; возвращает (кадры, начала кадров)."""
    if frame_len <= 0 or hop <= 0:
        raise ValueError("frame_len и hop должны быть положительными")
    if x.size < frame_len:
        raise ValueError("сигнал короче одного кадра")
    n_frames = 1 + (x.size - frame_len) // hop
    starts = np.arange(n_frames) * hop
    indices = starts[:, None] + np.arange(frame_len)[None, :]
    return x[indices], starts


def spectrum(x: np.ndarray, fs: int, n_fft: int | None = None,
             window: str = "hann") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Возвращает (частоты, амплитуды, дБ) амплитудного спектра.

    Используется формула mag=2|rfft(x·w)|/Σw, удобная для оценки
    амплитуд синусоид.  n_fft по умолчанию равен длине сигнала.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size if n_fft is None else min(n_fft, x.size)
    w = np.hanning(n) if window == "hann" else np.ones(n)
    segment = x[:n] * w
    mag = 2.0 * np.abs(np.fft.rfft(segment)) / max(np.sum(w), 1e-12)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    return freqs, mag, np.asarray(db(mag))


def load(path: str | Path) -> tuple[int, np.ndarray, str, int]:
    """Читает WAV/FLAC/OGG и возвращает (fs, моно float64, тип, число каналов).

    Для WAV используется scipy (сохраняется исходный dtype), для остальных
    форматов — soundfile.  Целые отсчёты нормируются на iinfo.max; uint8
    дополнительно сдвигается на 128.  Стерео сводится к моно.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"файл не найден: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"пустой файл: {path}")

    if path.suffix.lower() == ".wav":
        try:
            fs, raw = wavfile.read(path)             # scipy: (fs, data)
            dtype_name = str(raw.dtype)
            channels = 1 if raw.ndim == 1 else int(raw.shape[1])
            # Нормируем ДО усреднения каналов, иначе mean(int16) даст float64
            # с «сырыми» целыми значениями и масштаб будет потерян.
            if raw.dtype == np.uint8:                # 8-битный WAV: offset binary
                x = (raw.astype(np.float64) - 128.0) / 128.0
            elif np.issubdtype(raw.dtype, np.integer):
                x = raw.astype(np.float64) / np.iinfo(raw.dtype).max
            else:
                x = raw.astype(np.float64)
            if x.ndim == 2:
                x = x.mean(axis=1)                   # стерео → моно
            return int(fs), x, dtype_name, channels
        except Exception:
            pass  # ниже пробуем soundfile — он умеет больше вариантов WAV

    info = sf.info(path)
    data, fs = sf.read(path, dtype="float64", always_2d=True)
    channels = int(data.shape[1])
    x = data.mean(axis=1) if channels > 1 else data[:, 0]
    return int(fs), np.asarray(x, dtype=np.float64), str(info.subtype), channels


def save(path: str | Path, x: np.ndarray, fs: int, *,
         normalize: bool = False, subtype: str = "PCM_16") -> dict[str, float | int | bool]:
    """Сохраняет сигнал в WAV/FLAC с защитой от переполнения.

    Если normalize=True, выполняется пиковая нормировка к 0.99 с
    предупреждением.  Иначе пики > 1 обрезаются (clip), и в консоль
    выводится предупреждение с числом обрезанных отсчётов.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("сигнал содержит NaN или бесконечность")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    normalized = False
    clipped = 0
    if normalize and peak > 0.0:
        print(f"  ПРЕДУПРЕЖДЕНИЕ: пиковая нормировка {path.name}: "
              f"пик {peak:.3f} → 0.99")
        x = x * (0.99 / peak)
        normalized = True
    elif peak > 1.0:
        clipped = int(np.count_nonzero(np.abs(x) > 1.0))
        print(f"  ПРЕДУПРЕЖДЕНИЕ: {path.name}: {clipped} отсчётов обрезано "
              f"(пик {peak:.3f}); запись с clip")
        x = np.clip(x, -1.0, 1.0)
    sf.write(path, x, fs, subtype=subtype)
    return {"peak": float(np.max(np.abs(x))) if x.size else 0.0,
            "normalized": normalized, "clipped": clipped}


def plot_overview(x: np.ndarray, fs: int, path: str | Path, title: str,
                  n_fft: int = 2048, nperseg: int | None = None) -> Path:
    """Строит обзор: осциллограмма, фрагмент 20 мс, спектр и спектрограмма."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    t = np.arange(x.size) / fs
    if nperseg is None:
        nperseg = min(512, max(64, int(0.025 * fs)))
    nperseg = min(nperseg, x.size)
    hop = max(1, nperseg // 4)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].plot(t, x, "k-", linewidth=0.5)
    axes[0, 0].set_title("Осциллограмма целиком")
    axes[0, 0].set_xlabel("Время, с")
    axes[0, 0].set_ylabel("Амплитуда, отн. ед.")

    start = min(int(0.30 * fs), max(0, x.size - int(0.02 * fs)))
    stop = min(start + int(0.02 * fs), x.size)
    axes[0, 1].plot(t[start:stop] * 1000.0, x[start:stop], "k.-", markersize=3)
    axes[0, 1].set_title("Фрагмент 20 мс")
    axes[0, 1].set_xlabel("Время, мс")
    axes[0, 1].set_ylabel("Амплитуда, отн. ед.")

    freqs, _, sdb = spectrum(x, fs, n_fft=n_fft, window="hann")
    axes[1, 0].plot(freqs, sdb, "k-", linewidth=0.6)
    top = float(np.max(sdb))
    axes[1, 0].set_xlim(0.0, fs / 2.0)
    axes[1, 0].set_ylim(top - 80.0, top + 5.0)
    axes[1, 0].set_title(f"Спектр (Ханн, N={min(n_fft, x.size)})")
    axes[1, 0].set_xlabel("Частота, Гц")
    axes[1, 0].set_ylabel("Амплитуда, дБ")

    f, tt, s = spectrogram(x, fs=fs, window="hann", nperseg=nperseg,
                           noverlap=nperseg - hop, mode="magnitude")
    smag = np.asarray(db(s + 1e-10))
    mesh = axes[1, 1].pcolormesh(tt, f, smag, shading="auto", cmap="gray_r",
                                 vmin=float(np.max(smag)) - 80.0, vmax=float(np.max(smag)))
    axes[1, 1].set_title(f"Спектрограмма (окно {nperseg / fs * 1000:.1f} мс, "
                         f"шаг {hop / fs * 1000:.1f} мс)")
    axes[1, 1].set_xlabel("Время, с")
    axes[1, 1].set_ylabel("Частота, Гц")
    fig.colorbar(mesh, ax=axes[1, 1], label="Уровень, дБ")

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def parse_int_list(text: str) -> list[int]:
    """Разбирает список целых через запятую: '10,30,60' → [10, 30, 60]."""
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def parse_float_list(text: str) -> list[float]:
    """Разбирает список вещественных через запятую."""
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def iter_audio_files(path: str | Path) -> Iterable[Path]:
    """Возвращает файлы .wav/.flac/.ogg из файла или каталога (сортировка)."""
    path = Path(path)
    suffixes = {".wav", ".flac", ".ogg"}
    if path.is_file():
        if path.suffix.lower() not in suffixes:
            raise ValueError(f"неподдерживаемый формат: {path.suffix}")
        yield path
    elif path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in suffixes)
        if not files:
            raise ValueError(f"в каталоге нет звуковых файлов: {path}")
        yield from files
    else:
        raise FileNotFoundError(f"путь не найден: {path}")
