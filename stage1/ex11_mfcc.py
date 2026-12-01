"""ex11_mfcc.py — MFCC с нуля и сравнение с librosa (пример 11).

Этапы:
  1) мел-шкала: mel = 2595·lg(1 + f/700);
  2) 40 треугольных фильтров на диапазоне 0…fs/2;
  3) spectrogram(hamming, nperseg=400, hop=160, nfft=512, mode="psd");
  4) fb @ S → ln → DCT-II (norm="ortho") → первые 13 коэффициентов.

Ожидаемые формы: S 257×238, мел-энергии 40×238, MFCC 13×238.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import spectrogram

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
N_FFT = 512
NPERSEG = 400
HOP = 160
N_MELS = 40
N_MFCC = 13


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    """Читает WAV и возвращает (fs, float64 моно)."""
    fs, data = wavfile.read(path)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    return int(fs), data.astype(np.float64)


def hz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    """Перевод Гц в мел: 2595·lg(1 + f/700)."""
    return 2595.0 * np.log10(1.0 + np.asarray(freq) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    """Обратное преобразование мела в Гц."""
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(fs: int, n_fft: int, n_mels: int = N_MELS) -> np.ndarray:
    """Строит матрицу треугольных мел-фильтров размера (n_mels, n_fft//2+1)."""
    n_bins = n_fft // 2 + 1
    mel_points = np.linspace(float(hz_to_mel(0.0)), float(hz_to_mel(fs / 2.0)), n_mels + 2)
    hz_points = np.asarray(mel_to_hz(mel_points))
    bins = np.floor((n_fft + 1) * hz_points / fs).astype(int)  # номера FFT-бинов
    bins = np.clip(bins, 0, n_bins - 1)
    fb = np.zeros((n_mels, n_bins))
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        right = min(right, n_bins)
        for k in range(left, min(center, n_bins)):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)
    return fb


def main() -> None:
    """Считает MFCC вручную, печатает формы и сравнивает с librosa."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fs, x = read_mono(SOUNDS / "voice.wav")
    assert fs == FS
    f, t, s = spectrogram(x, fs=fs, window="hamming", nperseg=NPERSEG,
                          noverlap=NPERSEG - HOP, nfft=N_FFT, mode="psd")
    fb = mel_filterbank(fs, N_FFT, N_MELS)
    mel_energy = fb @ s                                  # 40 × кадры
    log_mel = np.log(mel_energy + 1e-12)                 # логарифм энергии
    mfcc = dct(log_mel, type=2, norm="ortho", axis=0)[:N_MFCC]  # 13 × кадры
    print("ex11: MFCC с нуля")
    print(f"  S (спектр):       {s.shape}  (контроль 257×238)")
    print(f"  мел-энергии:      {mel_energy.shape}  (контроль 40×238)")
    print(f"  MFCC:             {mfcc.shape}  (контроль 13×238)")
    print(f"  Δf={f[1] - f[0]:.2f} Гц, шаг кадров={HOP / fs * 1000:.0f} мс, "
          f"окно={NPERSEG / fs * 1000:.1f} мс")

    # Сравнение с librosa, если библиотека установлена.
    mfcc_lib: np.ndarray | None = None
    try:
        import librosa
        mfcc_lib = librosa.feature.mfcc(
            y=x, sr=fs, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP,
            win_length=NPERSEG, window="hamming", center=False,
            n_mels=N_MELS, fmin=0.0, fmax=fs / 2.0, power=2.0,
        )
        n = min(mfcc.shape[1], mfcc_lib.shape[1])
        # Коэффициенты нормируем по времени, чтобы сравнить форму, а не масштаб.
        a = (mfcc[:, :n] - mfcc[:, :n].mean(axis=1, keepdims=True)) / (mfcc[:, :n].std(axis=1, keepdims=True) + 1e-12)
        b = (mfcc_lib[:, :n] - mfcc_lib[:, :n].mean(axis=1, keepdims=True)) / (mfcc_lib[:, :n].std(axis=1, keepdims=True) + 1e-12)
        corr = np.mean(np.abs(np.sum(a * b, axis=1) / n))
        print(f"  librosa {librosa.__version__}: {mfcc_lib.shape}, "
              f"средняя |corr| нормированных коэффициентов={corr:.2f}")
        print("  Качественно: общая структура совпадает; отличаются масштаб")
        print("  (мел-фильтры Slaney и логарифм в librosa) и знаки коэффициентов.")
    except Exception as exc:  # noqa: BLE001 — сравнение необязательно
        print(f"  librosa недоступна ({type(exc).__name__}: {exc}); сравнение пропущено")

    # Графики: мел-фильтры и MFCC.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    im0 = axes[0].imshow(fb, aspect="auto", origin="lower", cmap="gray_r",
                         extent=[f[0], f[-1], 1, N_MELS])
    axes[0].set_xlabel("Частота, Гц")
    axes[0].set_ylabel("Номер мел-фильтра")
    axes[0].set_title("40 треугольных мел-фильтров")
    fig.colorbar(im0, ax=axes[0], label="Вес")
    im1 = axes[1].imshow(mfcc, aspect="auto", origin="lower", cmap="gray_r",
                         extent=[t[0], t[-1], 1, N_MFCC])
    axes[1].set_xlabel("Время, с")
    axes[1].set_ylabel("Номер кепстрального коэффициента")
    axes[1].set_title("MFCC с нуля (13 коэффициентов)")
    fig.colorbar(im1, ax=axes[1], label="Значение")
    fig.tight_layout()
    fig.savefig(FIGURES / "ex11_mfcc.png", dpi=150)
    plt.close(fig)

    if mfcc_lib is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        vmin = min(float(np.min(mfcc)), float(np.min(mfcc_lib)))
        vmax = max(float(np.max(mfcc)), float(np.max(mfcc_lib)))
        for ax, data, title in ((axes[0], mfcc, "MFCC вручную"),
                                (axes[1], mfcc_lib, "librosa.feature.mfcc")):
            im = ax.imshow(data, aspect="auto", origin="lower", cmap="gray_r",
                           vmin=vmin, vmax=vmax,
                           extent=[0, data.shape[1], 1, data.shape[0]])
            ax.set_xlabel("Номер кадра")
            ax.set_ylabel("Номер коэффициента")
            ax.set_title(title)
            fig.colorbar(im, ax=ax, label="Значение")
        fig.tight_layout()
        fig.savefig(FIGURES / "ex11_mfcc_vs_librosa.png", dpi=150)
        plt.close(fig)
        print(f"  график сравнения: {FIGURES / 'ex11_mfcc_vs_librosa.png'}")
    print(f"  график: {FIGURES / 'ex11_mfcc.png'}")


if __name__ == "__main__":
    main()
