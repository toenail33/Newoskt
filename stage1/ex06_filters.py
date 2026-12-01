"""ex06_filters.py — КИХ и БИХ ФНЧ 1 кГц (пример 6).

Сравниваются:
  * КИХ-фильтр firwin(101, 1000, window="hamming"): линейная фаза,
    задержка 50 отсчётов = 3.125 мс, cutoff firwin соответствует −6 дБ;
  * БИХ Баттерворт 4-го порядка в форме SOS: −3 дБ на 1000 Гц,
    нелинейная фаза, но малый порядок.

Фильтры применяются к ЛЧМ: lfilter для КИХ (с задержкой) и
sosfiltfilt для БИХ (нулевая фаза, удвоенное затухание, только offline).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import (butter, firwin, freqz, lfilter, sosfiltfilt,
                          sosfreqz, spectrogram)

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
FC = 1000.0


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно)."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def crossing(freqs: np.ndarray, db: np.ndarray, level: float) -> float:
    """Линейной интерполяцией находит частоту, где АЧХ равна level дБ."""
    idx = np.where(np.diff(np.sign(db - level)) != 0)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    return float(np.interp(level, [db[i], db[i + 1]], [freqs[i], freqs[i + 1]]))


def main() -> None:
    """Проектирует фильтры, печатает контрольные точки и строит графики."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, chirp = read_mono(SOUNDS / "chirp.wav")
    assert fs == FS

    # --- КИХ-фильтр: 101 отсчёт, окно Хэмминга, cutoff 1000 Гц ---
    taps = firwin(101, FC, window="hamming", fs=FS)
    w, h_fir = freqz(taps, worN=65536, fs=FS)
    db_fir = 20.0 * np.log10(np.abs(h_fir) + 1e-12)
    f3_fir = crossing(w, db_fir, -3.0)
    f2k_fir = float(np.interp(2000.0, w, db_fir))
    delay = (taps.size - 1) / 2.0                  # симметричная ИХ → линейная фаза
    print("ex06: КИХ ФНЧ, firwin(101, 1000, hamming)")
    print(f"  −3 дБ на {f3_fir:.1f} Гц (контроль 935.5), "
          f"на 2000 Гц {f2k_fir:.1f} дБ (контроль −59.6)")
    print(f"  задержка {delay:.0f} отсч. = {delay / FS * 1000:.3f} мс (контроль 3.125)")

    # --- БИХ-фильтр: Баттерворт 4-го порядка, SOS ---
    sos = butter(4, FC, btype="low", fs=FS, output="sos")
    w2, h_sos = sosfreqz(sos, worN=65536, fs=FS)
    db_sos = 20.0 * np.log10(np.abs(h_sos) + 1e-12)
    f3_sos = crossing(w2, db_sos, -3.0)
    f2k_sos = float(np.interp(2000.0, w2, db_sos))
    print("ex06: БИХ ФНЧ, butter(4, 1000, output='sos')")
    print(f"  −3 дБ на {f3_sos:.1f} Гц (контроль 1000), "
          f"на 2000 Гц {f2k_sos:.1f} дБ (контроль −25.5)")

    # --- Применение к ЛЧМ ---
    y_fir = lfilter(taps, [1.0], chirp)             # КИХ: сдвиг на 50 отсчётов
    y_iir = sosfiltfilt(sos, chirp)                 # БИХ: нулевая фаза
    # Проверяем задержку по импульсной характеристике.
    impulse = np.zeros(400)
    impulse[0] = 1.0
    ir = lfilter(taps, [1.0], impulse)
    measured_delay = int(np.argmax(np.abs(ir)))
    print(f"  измеренная задержка КИХ по ИХ: {measured_delay} отсч.")

    # Спектрограммы отфильтрованного ЛЧМ в одинаковом масштабе.
    panels = []
    for signal in (y_fir, y_iir):
        f, t, s = spectrogram(signal, fs=FS, window="hann", nperseg=256,
                              noverlap=192, mode="magnitude")
        panels.append((f, t, 20.0 * np.log10(s + 1e-10)))
    vmax = max(float(np.max(p[2])) for p in panels)
    vmin = vmax - 90.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(w, db_fir, "k-", label="КИХ, 101 отсчёт")
    axes[0, 0].plot(w2, db_sos, "k--", label="БИХ, 4-й порядок")
    axes[0, 0].axhline(-3.0, color="0.5", linestyle=":", linewidth=1)
    axes[0, 0].axvline(FC, color="0.5", linestyle=":", linewidth=1)
    axes[0, 0].set_xlim(0.0, 4000.0)
    axes[0, 0].set_ylim(-100.0, 5.0)
    axes[0, 0].set_xlabel("Частота, Гц")
    axes[0, 0].set_ylabel("АЧХ, дБ")
    axes[0, 0].set_title("АЧХ фильтров")
    axes[0, 0].legend()
    # Увеличенный фрагмент области среза.
    axes[0, 1].plot(w, db_fir, "k-", label="КИХ")
    axes[0, 1].plot(w2, db_sos, "k--", label="БИХ")
    axes[0, 1].axhline(-3.0, color="0.5", linestyle=":", linewidth=1)
    axes[0, 1].set_xlim(800.0, 1200.0)
    axes[0, 1].set_ylim(-30.0, 2.0)
    axes[0, 1].set_xlabel("Частота, Гц")
    axes[0, 1].set_ylabel("АЧХ, дБ")
    axes[0, 1].set_title("Область среза: −3 дБ")
    axes[0, 1].legend()
    for ax, (f, t, db), title in zip(
        axes[1], panels, ("КИХ + lfilter (задержка 3.125 мс)", "БИХ + sosfiltfilt (нулевая фаза)")
    ):
        mesh = ax.pcolormesh(t, f, db, shading="auto", cmap="gray_r", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Частота, Гц")
        fig.colorbar(mesh, ax=ax, label="Уровень, дБ")
    for ax in axes[0]:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ex06_filters.png", dpi=150)
    plt.close(fig)
    print(f"  график: {FIGURES / 'ex06_filters.png'}")


if __name__ == "__main__":
    main()
