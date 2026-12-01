"""ex05_spectrogram.py — спектрограмма ЛЧМ и щелчков (пример 5).

Сравниваются два окна: nperseg=128 и nperseg=1024 при перекрытии 3/4.
Короткое окно даёт хорошее разрешение по времени (шаг 2 мс) и позволяет
различить щелчки через 25 мс, но размывает линию ЛЧМ по частоте.
Длинное окно даёт Δf=15.6 Гц и узкую линию ЛЧМ, но щелчки сливаются.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно)."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def main() -> None:
    """Добавляет щелчки, строит две спектрограммы и печатает разрешения."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, chirp = read_mono(SOUNDS / "chirp.wav")
    assert fs == FS
    clicks = np.array([8000, 8400, 24000])        # положения щелчков, отсчёты
    x = chirp.copy()
    x[clicks] += 1.0                              # амплитуда щелчка 1.0

    print("ex05: спектрограмма ЛЧМ + щелчки; контроль Δf=125/15.6 Гц, шаг 2/16 мс")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    vmax = -200.0
    panels: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for nperseg in (128, 1024):
        noverlap = int(0.75 * nperseg)
        f, t, s = spectrogram(x, fs=fs, window="hann", nperseg=nperseg,
                              noverlap=noverlap, mode="magnitude")
        db = 20.0 * np.log10(s + 1e-10)
        vmax = max(vmax, float(np.max(db)))
        panels.append((f, t, db))
        hop_ms = (nperseg - noverlap) / fs * 1000.0
        print(f"  nperseg={nperseg:4d}: Δf={fs / nperseg:6.1f} Гц, "
              f"шаг={hop_ms:4.1f} мс, перекрытие={noverlap} отсч.")
    vmin = vmax - 90.0
    for ax, (f, t, db), nperseg in zip(axes, panels, (128, 1024)):
        mesh = ax.pcolormesh(t, f, db, shading="auto", cmap="gray_r",
                             vmin=vmin, vmax=vmax)
        ax.set_title(f"nperseg={nperseg}: Δf={fs / nperseg:.1f} Гц")
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Частота, Гц")
        ax.set_ylim(0.0, 8000.0)
        fig.colorbar(mesh, ax=ax, label="Уровень, дБ")
    fig.tight_layout()
    fig.savefig(FIGURES / "ex05_spectrogram_windows.png", dpi=150)
    plt.close(fig)
    print("  щелчки 8000 и 8400 отсч. = 25 мс: короткое окно разрешает, длинное сливает")
    print(f"  график: {FIGURES / 'ex05_spectrogram_windows.png'}")


if __name__ == "__main__":
    main()
