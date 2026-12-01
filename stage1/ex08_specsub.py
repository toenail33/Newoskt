"""ex08_specsub.py — спектральное вычитание (пример 8).

Модель: 0.5 с нулей (для оценки шума) + 0.5·аккорд; аддитивный белый шум
sigma=0.05, seed=8.  В STFT (nperseg=512, hop=128) шум оценивается как
средний модуль по кадрам t<0.4 с.  Правило: mag'=max(mag−α·noise, β·mag),
фаза остаётся исходной.  Остаточные «пятна» на спектрограмме — это
музыкальный шум (musical noise).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import istft, stft

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
NPERSEG = 512
HOP = 128
ALPHA = 2.0
BETA = 0.02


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
    n = min(reference.size, estimate.size)
    error = estimate[:n] - reference[:n]
    return 10.0 * np.log10(np.sum(reference[:n] ** 2) / max(np.sum(error ** 2), 1e-30))


def save_int16(name: str, x: np.ndarray, fs: int) -> None:
    """Сохраняет WAV int16 с ограничением."""
    n_clip = int(np.count_nonzero(np.abs(x) > 1.0))
    if n_clip:
        print(f"  ВНИМАНИЕ: {name}: обрезано {n_clip} отсчётов")
    wavfile.write(SOUNDS / name, fs,
                  np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16))


def main() -> None:
    """Выполняет спектральное вычитание и печатает SNR до/после."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, chord = read_mono(SOUNDS / "chord.wav")
    assert fs == FS
    rng = np.random.default_rng(8)
    clean = np.concatenate([np.zeros(int(0.5 * fs)), 0.5 * chord])
    noisy = clean + 0.05 * rng.standard_normal(clean.size)
    print(f"ex08: спектральное вычитание, α={ALPHA}, β={BETA}, "
          f"nperseg={NPERSEG}, hop={HOP}")

    # Прямое и обратное STFT; фаза берётся из зашумлённого сигнала.
    f, t, z = stft(noisy, fs=fs, window="hann", nperseg=NPERSEG,
                   noverlap=NPERSEG - HOP, boundary="zeros", padded=True)
    mag = np.abs(z)
    phase = np.angle(z)
    noise_frames = t < 0.4                       # кадры только из «тишины»
    noise = np.mean(mag[:, noise_frames], axis=1, keepdims=True)  # профиль шума
    mag_clean = np.maximum(mag - ALPHA * noise, BETA * mag)
    z_clean = mag_clean * np.exp(1j * phase)     # исходная фаза
    _, restored = istft(z_clean, fs=fs, window="hann", nperseg=NPERSEG,
                        noverlap=NPERSEG - HOP, boundary="zeros")
    restored = restored[:clean.size]             # обрезаем до исходной длины

    snr_before = snr_db(clean, noisy)
    snr_after = snr_db(clean, restored)
    print(f"  SNR до:  {snr_before:5.1f} дБ (контроль 11.3)")
    print(f"  SNR после: {snr_after:5.1f} дБ (контроль 21.0)")
    save_int16("specsub.wav", restored, fs)

    # Спектрограммы до/после в одинаковом масштабе.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    panels = []
    for signal in (noisy, restored):
        ff, tt, s = stft(signal, fs=fs, window="hann", nperseg=NPERSEG,
                         noverlap=NPERSEG - HOP, boundary="zeros", padded=True)
        panels.append((ff, tt, 20.0 * np.log10(np.abs(s) + 1e-10)))
    vmax = max(float(np.max(p[2])) for p in panels)
    vmin = vmax - 80.0
    for ax, (ff, tt, db), title in zip(axes, panels, ("До: шум + аккорд", "После: спектральное вычитание")):
        mesh = ax.pcolormesh(tt, ff, db, shading="auto", cmap="gray_r", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Частота, Гц")
        fig.colorbar(mesh, ax=ax, label="Уровень, дБ")
    fig.tight_layout()
    fig.savefig(FIGURES / "ex08_specsub.png", dpi=150)
    plt.close(fig)
    print("  остаточные пятна на правой панели — музыкальный шум")
    print(f"  файл: {SOUNDS / 'specsub.wav'}")
    print(f"  график: {FIGURES / 'ex08_specsub.png'}")


if __name__ == "__main__":
    main()
