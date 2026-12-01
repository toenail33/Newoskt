"""ex02_read.py — универсальное чтение WAV и уровни сигнала (пример 2).

Правила чтения:
  * scipy.io.wavfile.read возвращает (fs, x), а soundfile/librosa — (x, fs);
  * целочисленные отсчёты делятся на iinfo(dtype).max;
  * стерео сводится к моно усреднением каналов.

Печатает fs, dtype, форму, число каналов и длительность, пик и RMS в дБFS,
пик-фактор, а также строит осциллограмму целиком и фрагмент 20 мс.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"


def read_wav_float(path: Path) -> tuple[int, np.ndarray, np.dtype]:
    """Читает WAV любой разрядности и возвращает (fs, моно float64, исходный dtype).

    Целые типы нормируются на максимальное значение своего типа, чтобы
    получить диапазон [-1, 1].  Вещественные файлы уже нормированы.
    """
    fs, data = wavfile.read(path)                    # scipy: сначала fs, потом данные
    original_dtype = data.dtype                      # запоминаем исходный тип
    if data.ndim == 2:                               # многоканальный файл
        data = data.mean(axis=1)                     # сведение к моно
    if np.issubdtype(original_dtype, np.integer):    # целые отсчёты
        data = data.astype(np.float64) / np.iinfo(original_dtype).max
    else:                                            # float32/float64
        data = data.astype(np.float64)
    return int(fs), data, original_dtype


def levels_db(x: np.ndarray) -> tuple[float, float, float]:
    """Возвращает (пик дБFS, RMS дБFS, пик-фактор в разах)."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    peak_db = 20.0 * np.log10(max(peak, 1e-12))      # 0 дБFS = полная шкала 1.0
    rms_db = 20.0 * np.log10(max(rms, 1e-12))
    crest = peak / max(rms, 1e-12)                   # пик-фактор (безразмерный)
    return peak_db, rms_db, crest


def main() -> None:
    """Читает chord.wav, печатает паспорт сигнала и строит осциллограммы."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, x, dtype = read_wav_float(SOUNDS / "chord.wav")
    peak_db, rms_db, crest = levels_db(x)
    duration = x.size / fs
    print("ex02: универсальное чтение chord.wav")
    print(f"  fs={fs} Гц, dtype={dtype}, shape={x.shape}, каналов=1 (после сведения)")
    print(f"  длительность={duration:.3f} с, отсчётов={x.size}")
    print(f"  пик={peak_db:.2f} дБFS (контроль ≈0), RMS={rms_db:.2f} дБFS "
          f"(контроль −7.8), пик-фактор={crest:.2f} (контроль 2.44)")

    t = np.arange(x.size) / fs                       # полная ось времени
    # Фрагмент 20 мс выбираем в установившейся части, чтобы были видны периоды.
    start = int(0.50 * fs)
    stop = start + int(0.020 * fs)
    tf = t[start:stop]
    xf = x[start:stop]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(t, x, "k-", linewidth=0.6)
    axes[0].set_title("Аккорд: осциллограмма целиком")
    axes[0].set_xlabel("Время, с")
    axes[0].set_ylabel("Амплитуда, отн. ед.")
    axes[1].plot(tf * 1000.0, xf, "k.-", linewidth=0.8, markersize=3)
    axes[1].set_title("Фрагмент 20 мс (точки — отсчёты)")
    axes[1].set_xlabel("Время, мс")
    axes[1].set_ylabel("Амплитуда, отн. ед.")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ex02_chord_waveform.png", dpi=150)
    plt.close(fig)
    print(f"  график: {FIGURES / 'ex02_chord_waveform.png'}")


if __name__ == "__main__":
    main()
