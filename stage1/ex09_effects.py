"""ex09_effects.py — нормализация, фейды, эхо и реверберация (пример 9).

Нормализация RMS к −20 дБFS, плавные fade-in/out по 0.3 с, затем:
  * эхо: ИХ 0.6 с, h[0]=1, h[0.25c]=0.5, h[0.5c−1]=0.25, fftconvolve;
  * реверберация: ИХ 1.2 с — шум(seed=9)·exp(−t/0.2), ir[0]=4,
    пиковая нормировка; RT60≈6.9·τ≈1.38 с.

Длины результатов: 32000+9600−1=41599 и 32000+19200−1=51199 отсчётов.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
TARGET_RMS_DB = -20.0
FADE_SEC = 0.3


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно)."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def rms(x: np.ndarray) -> float:
    """Среднеквадратичное значение сигнала."""
    return float(np.sqrt(np.mean(x * x)))


def save_int16(name: str, x: np.ndarray, fs: int) -> None:
    """Сохраняет WAV int16, предупреждая об обрезке пиков."""
    peak = float(np.max(np.abs(x)))
    n_clip = int(np.count_nonzero(np.abs(x) > 1.0))
    if n_clip:
        print(f"  ВНИМАНИЕ: {name}: обрезано {n_clip} отсчётов, пик {peak:.3f}")
    data = np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(SOUNDS / name, fs, data)


def main() -> None:
    """Создаёт эхо и реверберацию, печатает длины и RT60."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, x = read_mono(SOUNDS / "chord.wav")
    assert fs == FS

    # 1. Нормализация RMS к −20 дБFS.
    rms_before = rms(x)
    target = 10.0 ** (TARGET_RMS_DB / 20.0)
    x = x * (target / max(rms_before, 1e-12))
    print(f"ex09: RMS до {20 * np.log10(rms_before):.1f} дБFS, "
          f"после {20 * np.log10(rms(x)):.1f} дБFS (контроль −7.8 → −20)")

    # 2. Fade-in/out по 0.3 с линейной огибающей.
    nfade = int(FADE_SEC * fs)
    fade_in = np.linspace(0.0, 1.0, nfade)
    fade_out = np.linspace(1.0, 0.0, nfade)
    x[:nfade] *= fade_in
    x[-nfade:] *= fade_out
    print(f"  фейды по {FADE_SEC:.1f} с ({nfade} отсч.), "
          f"RMS после фейдов {20 * np.log10(rms(x)):.1f} дБFS")

    # 3. Эхо: разреженная ИХ длиной 0.6 с.
    n_echo = int(0.6 * fs)
    h_echo = np.zeros(n_echo)
    h_echo[0] = 1.0
    h_echo[int(0.25 * fs)] = 0.5
    h_echo[int(0.5 * fs) - 1] = 0.25
    echo = fftconvolve(x, h_echo, mode="full")
    print(f"  эхо: длина {echo.size} отсч. (контроль 41599)")

    # 4. Реверберация: шумовая ИХ с экспоненциальным затуханием.
    n_rev = int(1.2 * fs)
    t_ir = np.arange(n_rev) / fs
    rng = np.random.default_rng(9)
    ir = rng.standard_normal(n_rev) * np.exp(-t_ir / 0.2)  # τ=0.2 с
    ir[0] = 4.0                                             # прямой звук
    ir /= np.max(np.abs(ir))                                # пиковая нормировка
    reverb = fftconvolve(x, ir, mode="full")
    peak_reverb = float(np.max(np.abs(reverb)))
    if peak_reverb > 0.99:                                  # защита от клиппинга
        print(f"  ВНИМАНИЕ: пик реверба {peak_reverb:.2f} > 0.99 — "
              f"выполняется пиковая нормализация выхода")
        reverb *= 0.99 / peak_reverb
    rt60 = 6.9 * 0.2
    print(f"  реверб: длина {reverb.size} отсч. (контроль 51199), "
          f"RT60≈6.9·τ={rt60:.2f} с (контроль 1.4)")

    save_int16("echo.wav", echo, fs)
    save_int16("reverb.wav", reverb, fs)

    # График: три сигнала, одинаковые оси.
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, signal, title in (
        (axes[0], x, "Сухой сигнал: RMS −20 дБFS, фейды 0.3 с"),
        (axes[1], echo, "Эхо: задержки 0 / 250 / 500 мс"),
        (axes[2], reverb, "Реверберация: RT60≈1.4 с"),
    ):
        t = np.arange(signal.size) / fs
        ax.plot(t, signal, "k-", linewidth=0.5)
        ax.set_ylabel("Амплитуда, отн. ед.")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Время, с")
    fig.tight_layout()
    fig.savefig(FIGURES / "ex09_effects.png", dpi=150)
    plt.close(fig)
    print(f"  файлы: echo.wav, reverb.wav")
    print(f"  график: {FIGURES / 'ex09_effects.png'}")


if __name__ == "__main__":
    main()
