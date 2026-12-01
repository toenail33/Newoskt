"""real_recording.py — повторение примеров 2, 4 и 5 на реальных записях.

Источники:
  * data/real_speech.wav — три фразы из Open Speech Repository
    (public domain, 8 кГц, 16 бит, моно), склеенные с паузами 0.3 с;
  * data/real_music_48k_stereo.wav — фрагмент 20 с фортепианной пьесы
    «Little Trumpet» с Wikimedia Commons, 48 кГц, 16 бит, стерео.

Скрипт выполняет:
  2) чтение любого формата и уровни (пик/RMS/пик-фактор);
  4) спектр с окном Ханна и поиск пиков;
  5) спектрограмму с обоснованным окном.
Результаты сохраняются в figures/ и data/real_recording_report.txt.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks, spectrogram

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = Path(__file__).resolve().parent / "figures"
REPORT = DATA / "real_recording_report.txt"


def read_any(path: Path) -> tuple[int, np.ndarray, np.dtype, int]:
    """Читает WAV любой разрядности/канальности; возвращает (fs, моно float, dtype, каналы)."""
    fs, data = wavfile.read(path)                 # scipy: сначала fs, потом массив
    original_dtype = data.dtype
    channels = 1 if data.ndim == 1 else int(data.shape[1])
    if data.ndim == 2:                            # стерео → моно
        data = data.mean(axis=1)
    if np.issubdtype(original_dtype, np.integer): # целые → [-1, 1]
        data = data.astype(np.float64) / np.iinfo(original_dtype).max
    else:
        data = data.astype(np.float64)
    return int(fs), data, original_dtype, channels


def levels(x: np.ndarray) -> tuple[float, float, float]:
    """Возвращает пик дБFS, RMS дБFS и пик-фактор."""
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    return (20.0 * np.log10(max(peak, 1e-12)),
            20.0 * np.log10(max(rms, 1e-12)),
            peak / max(rms, 1e-12))


def analyze(name: str, path: Path, n_fft: int, nperseg: int, hop: int,
            fmax_plot: float, lines: list[str]) -> None:
    """Анализирует один реальный файл и добавляет строки в текстовый отчёт."""
    fs, x, dtype, channels = read_any(path)
    peak_db, rms_db, crest = levels(x)
    n_clip = int(np.count_nonzero(np.abs(x) >= 0.999))
    lines.append(f"\n{name}: {path.name}")
    lines.append(f"  fs={fs} Гц, dtype={dtype}, каналов={channels}, "
                 f"длительность={x.size / fs:.2f} с")
    lines.append(f"  пик={peak_db:.1f} дБFS, RMS={rms_db:.1f} дБFS, "
                 f"пик-фактор={crest:.2f}, клиппинг={n_clip} отсч.")
    print(f"{name}: fs={fs}, {x.size / fs:.2f} с, пик={peak_db:.1f} дБFS, "
          f"RMS={rms_db:.1f} дБFS, пик-фактор={crest:.2f}, клиппинг={n_clip}")

    # Осциллограмма целиком и фрагмент 20 мс.
    t = np.arange(x.size) / fs
    start = int(0.30 * fs)
    stop = min(start + int(0.020 * fs), x.size)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    axes[0].plot(t, x, "k-", linewidth=0.5)
    axes[0].set_xlabel("Время, с")
    axes[0].set_ylabel("Амплитуда, отн. ед.")
    axes[0].set_title(f"{name}: осциллограмма целиком")
    axes[1].plot(t[start:stop] * 1000.0, x[start:stop], "k.-", markersize=3)
    axes[1].set_xlabel("Время, мс")
    axes[1].set_ylabel("Амплитуда, отн. ед.")
    axes[1].set_title("Фрагмент 20 мс (точки — отсчёты)")

    # Спектр с окном Ханна; N=2048 или 4096 в зависимости от fs.
    n = min(n_fft, x.size)
    w = np.hanning(n)
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    mag = 2.0 * np.abs(np.fft.rfft(x[:n] * w)) / np.sum(w)
    db = 20.0 * np.log10(mag + 1e-12)
    axes[2].plot(freq, db, "k-", linewidth=0.6)
    axes[2].set_xlim(0.0, fmax_plot)
    top = float(np.max(db))
    axes[2].set_ylim(top - 80.0, top + 5.0)
    axes[2].set_xlabel("Частота, Гц")
    axes[2].set_ylabel("Амплитуда, дБ")
    axes[2].set_title(f"Спектр (Ханн, N={n}, Δf={fs / n:.1f} Гц)")
    peaks, _ = find_peaks(db, height=top - 40.0, distance=max(2, int(50.0 / (fs / n))))
    if peaks.size:
        strongest = peaks[np.argsort(db[peaks])[-5:]][::-1]
        lines.append("  сильные спектральные пики, Гц: " +
                     ", ".join(f"{freq[i]:.0f}" for i in strongest))
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / f"real_{name}.png", dpi=150)
    plt.close(fig)

    # Спектрограмма: окно выбрано из компромисса время–частота.
    f, tt, s = spectrogram(x, fs=fs, window="hann", nperseg=nperseg,
                           noverlap=nperseg - hop, mode="magnitude")
    sdb = 20.0 * np.log10(s + 1e-10)
    vmax = float(np.max(sdb))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    mesh = ax.pcolormesh(tt, f, sdb, shading="auto", cmap="gray_r",
                         vmin=vmax - 80.0, vmax=vmax)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Частота, Гц")
    ax.set_title(f"{name}: спектрограмма (окно {nperseg / fs * 1000:.0f} мс, "
                 f"шаг {hop / fs * 1000:.1f} мс)")
    ax.set_ylim(0.0, min(fmax_plot, fs / 2.0))
    fig.colorbar(mesh, ax=ax, label="Уровень, дБ")
    fig.tight_layout()
    fig.savefig(FIGURES / f"real_{name}_spec.png", dpi=150)
    plt.close(fig)
    lines.append(f"  спектрограмма: nperseg={nperseg} ({nperseg / fs * 1000:.0f} мс), "
                 f"hop={hop} ({hop / fs * 1000:.1f} мс), Δf={fs / nperseg:.1f} Гц")


def main() -> None:
    """Запускает анализ речи и музыки, сохраняет отчёт и графики."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    lines = ["Повторение примеров 2, 4, 5 на реальных записях",
             "=" * 55]
    analyze("speech", DATA / "real_speech.wav", n_fft=2048, nperseg=256, hop=64,
            fmax_plot=4000.0, lines=lines)
    analyze("music", DATA / "real_music_48k_stereo.wav", n_fft=4096, nperseg=2048,
            hop=512, fmax_plot=20000.0, lines=lines)
    lines.extend([
        "",
        "Отличия от синтетических примеров:",
        "  * спектр речи не дискретный: форманты, шумовые согласные, нестационарность;",
        "  * у музыки богатый гармонический спектр и длинные затухания, много пиков;",
        "  * реальные записи содержат собственный шум и неровную АЧХ тракта;",
        "  * для речи окно 32 мс/шаг 8 мс, для музыки 43 мс/шаг 10.7 мс —",
        "    разный компромисс время–частота.",
    ])
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nотчёт: {REPORT}")
    print(f"графики: {FIGURES}/real_*.png")


if __name__ == "__main__":
    main()
