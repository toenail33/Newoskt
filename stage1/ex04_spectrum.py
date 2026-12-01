"""ex04_spectrum.py — спектр аккорда и растекание окон (пример 4).

Спектр считается как амплитудный: mag=2|rfft(x*w)|/Σw.  Для N=2048 при
fs=16 кГц шаг по частоте Δf=fs/N=7.81 Гц.  Сравниваются окна boxcar,
hann и blackman: чем ниже боковые лепестки, тем меньше растекание, но
шире главный лепесток.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks, get_window

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
N = 2048


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно)."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def amplitude_spectrum(x: np.ndarray, window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (частоты, амплитуды) для окна window."""
    spectrum = 2.0 * np.abs(np.fft.rfft(x * window)) / np.sum(window)
    freqs = np.fft.rfftfreq(x.size, d=1.0 / FS)
    return freqs, spectrum


def main() -> None:
    """Считает спектры тремя окнами и печатает параметры найденных пиков."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, x = read_mono(SOUNDS / "chord.wav")
    assert fs == FS
    segment = x[:N]                                  # ровно N отсчётов для БПФ
    windows = {
        "boxcar": get_window("boxcar", N),
        "hann": get_window("hann", N),
        "blackman": get_window("blackman", N),
    }
    print(f"ex04: спектр аккорда, N={N}, Δf={FS / N:.2f} Гц")
    print("  окно     | пики, Гц              | амплитуды (контроль 0.218–0.305 / 0.29–0.33)")
    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, window in windows.items():
        freqs, mag = amplitude_spectrum(segment, window)
        db = 20.0 * np.log10(mag + 1e-12)
        peaks, props = find_peaks(db, height=-20.0, distance=4)
        mask = (freqs[peaks] >= 150.0) & (freqs[peaks] <= 500.0)  # только область аккорда
        peaks = peaks[mask]
        freqs_peak = freqs[peaks]
        amps_peak = mag[peaks]
        print(f"  {name:<8} | {', '.join(f'{f:6.1f}' for f in freqs_peak):<21} | "
              f"{', '.join(f'{a:.3f}' for a in amps_peak)}")
        results[name] = (freqs, db)

    # График в одной области: 150–500 Гц, −100…0 дБ.
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = {"boxcar": "k-", "hann": "k--", "blackman": "k:"}
    for name, (freqs, db) in results.items():
        ax.plot(freqs, db, styles[name], linewidth=1.1, label=name)
    ax.set_xlim(150.0, 500.0)
    ax.set_ylim(-100.0, 0.0)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплитуда, дБ (отн. 1.0)")
    ax.set_title("Спектр аккорда: сравнение окон (N=2048)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "ex04_windows.png", dpi=150)
    plt.close(fig)
    print("  контроль пиков: 265.6 / 328.1 / 390.6 Гц")
    print(f"  график: {FIGURES / 'ex04_windows.png'}")


if __name__ == "__main__":
    main()
