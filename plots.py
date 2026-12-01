"""plots.py — графики в полутоновой стилистике с русскими подписями.

Все сравнения «до/после» строятся с одинаковыми пределами осей и
одинаковой цветовой шкалой; для линий используются k-, k--, k:.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

import audioutils as au
import processing as pr


def overview(x: np.ndarray, fs: int, path: str | Path, title: str,
             n_fft: int | None = None, nperseg: int | None = None) -> Path:
    """Строит обзорный график (осциллограмма, фрагмент, спектр, спектрограмма)."""
    if n_fft is None:
        n_fft = min(4096, max(1024, 2 ** int(np.log2(max(1024, x.size // 8)))))
    if nperseg is None:
        nperseg = max(64, int(0.025 * fs))
    return au.plot_overview(x, fs, path, title, n_fft=n_fft, nperseg=nperseg)


def comparison(before: np.ndarray, after: np.ndarray, fs: int, path: str | Path,
               title: str, *, snr_before: float | None = None,
               snr_after: float | None = None, reference: np.ndarray | None = None) -> Path:
    """Строит сравнение до/после: осциллограмма, спектр, спектрограмма."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(before.size, after.size)
    before, after = before[:n], after[:n]
    t = np.arange(n) / fs
    n_fft = min(4096, n)
    freqs_b, _, sdb_b = au.spectrum(before, fs, n_fft=n_fft)
    freqs_a, _, sdb_a = au.spectrum(after, fs, n_fft=n_fft)
    top = max(float(np.max(sdb_b)), float(np.max(sdb_a)))
    y_lo, y_hi = top - 80.0, top + 5.0

    nperseg = min(max(128, int(0.032 * fs)), n)
    noverlap = int(0.75 * nperseg)
    f_b, t_b, s_b = spectrogram(before, fs=fs, window="hann", nperseg=nperseg,
                                noverlap=noverlap, mode="magnitude")
    f_a, t_a, s_a = spectrogram(after, fs=fs, window="hann", nperseg=nperseg,
                                noverlap=noverlap, mode="magnitude")
    db_b = np.asarray(au.db(s_b + 1e-10))
    db_a = np.asarray(au.db(s_a + 1e-10))
    vmax = max(float(np.max(db_b)), float(np.max(db_a)))
    vmin = vmax - 80.0

    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    ymax = max(float(np.max(np.abs(before))), float(np.max(np.abs(after))), 1e-6) * 1.05
    for col, signal in enumerate((before, after)):
        label = "До" if col == 0 else "После"
        axes[0, col].plot(t, signal, "k-" if col == 0 else "k--", linewidth=0.5)
        if reference is not None and col == 0:
            axes[0, col].plot(t, reference[:n], "k:", linewidth=0.6, label="эталон")
            axes[0, col].legend(loc="upper right")
        axes[0, col].set_ylim(-ymax, ymax)
        axes[0, col].set_title(f"{label}: осциллограмма")
        axes[0, col].set_xlabel("Время, с")
        axes[0, col].set_ylabel("Амплитуда, отн. ед.")

        f = freqs_b if col == 0 else freqs_a
        sdb = sdb_b if col == 0 else sdb_a
        axes[1, col].plot(f, sdb, "k-" if col == 0 else "k--", linewidth=0.6)
        axes[1, col].set_xlim(0.0, fs / 2.0)
        axes[1, col].set_ylim(y_lo, y_hi)
        axes[1, col].set_title(f"{label}: спектр (Ханн, N={n_fft})")
        axes[1, col].set_xlabel("Частота, Гц")
        axes[1, col].set_ylabel("Амплитуда, дБ")

        ff, tt, sdb2 = (f_b, t_b, db_b) if col == 0 else (f_a, t_a, db_a)
        mesh = axes[2, col].pcolormesh(tt, ff, sdb2, shading="auto", cmap="gray_r",
                                       vmin=vmin, vmax=vmax)
        axes[2, col].set_title(f"{label}: спектрограмма")
        axes[2, col].set_xlabel("Время, с")
        axes[2, col].set_ylabel("Частота, Гц")
        fig.colorbar(mesh, ax=axes[2, col], label="Уровень, дБ")

    subtitle = title
    if snr_before is not None and snr_after is not None:
        subtitle += f"; SNR {snr_before:.1f} → {snr_after:.1f} дБ"
    fig.suptitle(subtitle)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def filter_response(curves: list[tuple[str, np.ndarray]], fs: int, path: str | Path,
                    harmonics: tuple[float, ...], title: str) -> Path:
    """Рисует АЧХ одного или нескольких SOS-фильтров и отмечает гармоники."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    styles = ["k-", "k--", "k:", "k-."]
    for i, (label, sos) in enumerate(curves):
        f, db = pr.frequency_response(sos, fs)
        axes[0].plot(f, db, styles[i % len(styles)], linewidth=1.0, label=label)
        axes[1].plot(f, db, styles[i % len(styles)], linewidth=1.0, label=label)
    for ax in axes:
        for h in harmonics:
            ax.axvline(h, color="0.75", linestyle=":", linewidth=0.6)
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("АЧХ, дБ")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_xlim(0.0, min(fs / 2.0, 1200.0))
    axes[0].set_ylim(-80.0, 5.0)
    axes[0].set_title("АЧХ: 0…1200 Гц")
    axes[1].set_xlim(0.0, min(fs / 2.0, 550.0))
    axes[1].set_ylim(-60.0, 5.0)
    axes[1].set_title("АЧХ: область гармоник 50…500 Гц")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def sweep_metrics(rows: list[dict], path: str | Path) -> Path:
    """Строит графики «метрика–Q» для всех файлов и уровней помехи.

    rows — словари с ключами file, q, level_db, snr_after_db,
    suppress_min_db, retention_db.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted({str(r["file"]) for r in rows})
    levels = sorted({float(r["level_db"]) for r in rows})
    metrics = [
        ("snr_after_db", "SNR после, дБ"),
        ("suppress_min_db", "Мин. подавление, дБ"),
        ("retention_db", "Речевая полоса, дБ"),
    ]
    styles = ["k-", "k--", "k:", "k-."]
    markers = ["o", "s", "^", "v"]
    fig, axes = plt.subplots(len(metrics), len(files), figsize=(6.0 * len(files), 10),
                             squeeze=False)
    for col, fname in enumerate(files):
        for row_i, (key, ylabel) in enumerate(metrics):
            ax = axes[row_i, col]
            for li, level in enumerate(levels):
                subset = sorted(
                    [r for r in rows if str(r["file"]) == fname and float(r["level_db"]) == level],
                    key=lambda r: float(r["q"]))
                if not subset:
                    continue
                xs = [float(r["q"]) for r in subset]
                ys = [float(r[key]) if r.get(key) is not None else np.nan for r in subset]
                ax.plot(xs, ys, styles[li % len(styles)], marker=markers[li % len(markers)],
                        markersize=4, label=f"фон {level:+.0f} дБ")
            q_all = sorted({float(r["q"]) for r in rows if str(r["file"]) == fname})
            if q_all:
                ax.set_xticks(q_all)
                ax.set_xticklabels([f"{q:g}" for q in q_all])
            ax.tick_params(labelsize=9)
            ax.set_xlabel("Добротность Q", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_title(f"{Path(fname).stem}: {ylabel.split(',')[0]}", fontsize=10)
            ax.grid(True, alpha=0.3)
            if row_i == 0:
                ax.legend(fontsize=8)
    fig.suptitle("Часть В: влияние Q и уровня фона 50 Гц с гармониками")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
