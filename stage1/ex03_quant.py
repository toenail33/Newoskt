"""ex03_quant.py — квантование и децимация (пример 3).

Часть 1. Квантование тона 440 Гц до 4/6/8/10/12 бит.  Шаг q=2^(1-b)
соответствует полной шкале [-1, 1].  SNR считается по эталону:
SNR = 10 lg(Σ ref² / Σ err²), теоретическая оценка — 6.02b+1.76 дБ
для синуса полной шкалы; при амплитуде 0.5 вычитается 6.02 дБ.

Часть 2. Децимация ЛЧМ 16 → 4 кГц:
  * x[::4] — без ФНЧ, поэтому частоты выше 2 кГц заворачиваются;
  * resample_poly(x, 1, 4) — с КИХ-ФНЧ, частота выше 2 кГц подавлена.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram, resample_poly

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно в диапазоне [-1, 1])."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def quantize(x: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    """Квантует сигнал с шагом q=2^(1-bits) и возвращает (y, q)."""
    q = 2.0 ** (1 - bits)                       # шаг квантования
    y = np.round(x / q) * q                     # равномерное квантование
    y = np.clip(y, -1.0, 1.0 - q / 2.0)         # не выходим за шкалу
    return y, q


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """SNR по эталону: 10 lg(сумма ref² / сумма err²)."""
    error = estimate - reference
    return 10.0 * np.log10(np.sum(reference ** 2) / max(np.sum(error ** 2), 1e-30))


def save_float32(name: str, x: np.ndarray, fs: int) -> None:
    """Сохраняет вещественный сигнал в WAV float32 с ограничением [-1, 1]."""
    clipped = np.clip(x, -1.0, 1.0)
    wavfile.write(SOUNDS / name, fs, clipped.astype(np.float32))


def main() -> None:
    """Выполняет квантование, децимацию и строит сравнительные графики."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, tone = read_mono(SOUNDS / "tone.wav")
    assert fs == FS

    print("ex03, часть 1: квантование тона, амплитуда 0.5")
    print("  бит | q      | SNR изм., дБ | теория, дБ")
    for bits in (4, 6, 8, 10, 12):
        quantized, q = quantize(tone, bits)
        measured = snr_db(tone, quantized)
        theory = 6.02 * bits + 1.76 + 20.0 * np.log10(0.5)  # поправка на амплитуду
        print(f"  {bits:3d} | {q:.4f} | {measured:11.1f} | {theory:9.1f}")
    print("  контроль: 20.4 / 44.7 / 68.5 дБ (на ~6 дБ ниже теории полной шкалы)")

    # Часть 2. Децимация ЛЧМ.
    _, chirp = read_mono(SOUNDS / "chirp.wav")
    naive = chirp[::4]                          # срез без предварительного ФНЧ
    anti = resample_poly(chirp, up=1, down=4)   # полифазный КИХ-ФНЧ + децимация
    fs_new = fs // 4
    save_float32("chirp_naive.wav", naive, fs_new)
    save_float32("chirp_poly.wav", anti, fs_new)
    print(f"\nex03, часть 2: децимация {fs} → {fs_new} Гц, "
          f"naive={naive.size} отсч., poly={anti.size} отсч.")

    # Оценка мгновенной частоты по максимуму спектрограммы.
    def dominant_freq(signal: np.ndarray, t_center: float) -> tuple[float, float]:
        """Возвращает (доминирующая частота, уровень) в окне 40 мс около t_center."""
        nper = 256
        f, tt, s = spectrogram(signal, fs=fs_new, window="hann", nperseg=nper,
                               noverlap=int(0.75 * nper), mode="magnitude")
        j = int(np.argmin(np.abs(tt - t_center)))
        k = int(np.argmax(s[:, j]))
        level_db = 20.0 * np.log10(max(float(s[k, j]), 1e-12))
        return float(f[k]), level_db

    for tm in (0.5, 1.0, 1.5, 1.8):
        f_true = 100.0 + (4000.0 - 100.0) * tm / 2.0
        f_alias = abs(f_true - fs_new * round(f_true / fs_new)) if f_true > fs_new / 2 else f_true
        fn, ln = dominant_freq(naive, tm)
        fp, lp = dominant_freq(anti, tm)
        print(f"  t={tm:.1f} с: f_ЛЧМ={f_true:6.0f} Гц, ожидаемый алиас={f_alias:6.0f} Гц, "
              f"naive={fn:6.0f} Гц ({ln:5.1f} дБ), poly={fp:6.0f} Гц ({lp:5.1f} дБ)")

    # Спектрограммы с одинаковыми осями и цветовой шкалой.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, signal, title in (
        (axes[0], naive, "Срез x[::4]: алиасинг"),
        (axes[1], anti, "resample_poly(1,4): ФНЧ"),
    ):
        f, tt, s = spectrogram(signal, fs=fs_new, window="hann", nperseg=256,
                               noverlap=192, mode="magnitude")
        db = 20.0 * np.log10(s + 1e-10)
        mesh = ax.pcolormesh(tt, f, db, shading="auto", cmap="gray_r",
                             vmin=-80, vmax=0)
        ax.set_title(title)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Частота, Гц")
        fig.colorbar(mesh, ax=ax, label="Уровень, дБ")
    fig.tight_layout()
    fig.savefig(FIGURES / "ex03_decimation.png", dpi=150)
    plt.close(fig)
    print(f"  график: {FIGURES / 'ex03_decimation.png'}")


if __name__ == "__main__":
    main()
