"""ex07_denoise.py — режекторный фильтр 50 Гц + полосовой 400–480 Гц (пример 7).

Исходный noisy.wav содержит полезный тон 440 Гц, белый шум и фон 50 Гц.
Сначала iirnotch(50, Q=30) убирает наводку, затем полосовой Баттерворт
4-го порядка 400–480 Гц оставляет только полезный тон.

SNR считается относительно известного эталона 0.5·sin(2π·440t), а не
относительно отфильтрованного сигнала.  Края 0.1 с исключаются, потому
что filtfilt/sosfiltfilt дают переходные процессы.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import (butter, filtfilt, iirnotch, sosfiltfilt,
                          spectrogram, tf2sos)

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
F0 = 440.0
Q = 30.0


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно)."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """SNR по эталону в дБ."""
    error = estimate - reference
    return 10.0 * np.log10(np.sum(reference ** 2) / max(np.sum(error ** 2), 1e-30))


def save_int16(name: str, x: np.ndarray, fs: int) -> None:
    """Сохраняет WAV int16 с ограничением и предупреждением об обрезке."""
    peak = float(np.max(np.abs(x)))
    n_clip = int(np.count_nonzero(np.abs(x) > 1.0))
    if n_clip:
        print(f"  ВНИМАНИЕ: {name}: {n_clip} отсчётов обрезано (пик {peak:.3f})")
    data = np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(SOUNDS / name, fs, data)


def main() -> None:
    """Выполняет каскад фильтров и печатает SNR на каждом шаге."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, noisy = read_mono(SOUNDS / "noisy.wav")
    assert fs == FS
    t = np.arange(noisy.size) / fs
    reference = 0.5 * np.sin(2.0 * np.pi * F0 * t)   # известный эталон

    # 1. Режекторный фильтр на 50 Гц; biquad переводим в SOS для устойчивости.
    b_notch, a_notch = iirnotch(50.0, Q, fs=FS)
    sos_notch = tf2sos(b_notch, a_notch)
    y_notch = sosfiltfilt(sos_notch, noisy)
    snr0 = snr_db(reference, noisy)
    snr1 = snr_db(reference, y_notch)

    # 2. Полосовой фильтр 400–480 Гц, Баттерворт 4-го порядка, SOS.
    sos_bp = butter(4, [400.0, 480.0], btype="bandpass", fs=FS, output="sos")
    y_bp = sosfiltfilt(sos_bp, y_notch)
    snr2 = snr_db(reference, y_bp)

    # SNR без краевых переходных процессов (по 0.1 с с каждой стороны).
    margin = int(0.1 * fs)
    snr2_clean = snr_db(reference[margin:-margin], y_bp[margin:-margin])

    print("ex07: подавление фона 50 Гц и полосовая фильтрация")
    print(f"  SNR исходный:            {snr0:5.1f} дБ (контроль 6.2)")
    print(f"  после notch(50, Q=30):   {snr1:5.1f} дБ (контроль 10.9)")
    print(f"  после полосового 400–480:{snr2:5.1f} дБ (контроль 23.5)")
    print(f"  без краёв 0.1 с:         {snr2_clean:5.1f} дБ (контроль 31.4)")
    print(f"  полоса режекции −3 дБ:   {50.0 / Q:.2f} Гц (Q=30)")

    # Сохраняем результат.
    save_int16("denoised.wav", y_bp, fs)

    # График: осциллограммы и спектры до/после в одинаковых масштабах.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(t, noisy, "k-", linewidth=0.5, label="исходный")
    axes[0, 0].plot(t, y_bp, "k--", linewidth=0.7, label="после обработки")
    axes[0, 0].set_xlim(0.0, 0.5)
    axes[0, 0].set_ylim(-1.1, 1.1)
    axes[0, 0].set_xlabel("Время, с")
    axes[0, 0].set_ylabel("Амплитуда, отн. ед.")
    axes[0, 0].set_title("Осциллограмма (фрагмент 0.5 с)")
    axes[0, 0].legend()

    for ax, signal, title in ((axes[0, 1], noisy, "Спектр до"),
                              (axes[1, 0], y_bp, "Спектр после")):
        n = 4096
        w = np.hanning(n)
        freq = np.fft.rfftfreq(n, 1.0 / fs)
        mag = 20.0 * np.log10(2.0 * np.abs(np.fft.rfft(signal[:n] * w)) / np.sum(w) + 1e-12)
        ax.plot(freq, mag, "k-", linewidth=0.7)
        ax.set_xlim(0.0, 1000.0)
        ax.set_ylim(-100.0, 0.0)
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Амплитуда, дБ")
        ax.set_title(title)

    f, tt, s = spectrogram(y_bp, fs=FS, window="hann", nperseg=512,
                           noverlap=384, mode="magnitude")
    mesh = axes[1, 1].pcolormesh(tt, f, 20.0 * np.log10(s + 1e-10), shading="auto",
                                 cmap="gray_r", vmin=-90, vmax=0)
    axes[1, 1].set_xlabel("Время, с")
    axes[1, 1].set_ylabel("Частота, Гц")
    axes[1, 1].set_title("Спектрограмма после обработки")
    fig.colorbar(mesh, ax=axes[1, 1], label="Уровень, дБ")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ex07_denoise.png", dpi=150)
    plt.close(fig)
    print(f"  файл: {SOUNDS / 'denoised.wav'}")
    print(f"  график: {FIGURES / 'ex07_denoise.png'}")


if __name__ == "__main__":
    main()
