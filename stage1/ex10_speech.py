"""ex10_speech.py — модель речи, VAD и оценка F0 (пример 10).

План (F0, длительность): (0, .30)(120, .40)(0, .25)(180, .50)
                        (0, .30)(150, .35)(0, .30).
Слог — сумма 19 гармоник с амплитудами 1/k, огибающая hanning^0.3,
плюс шум 0.005 (seed=10); весь сигнал нормируется к пику −2 дБFS.

Кадры 25 мс / 10 мс строятся индексным массивом без цикла.  VAD:
энергия кадра выше максимума −30 дБ.  F0 — по автокорреляции в диапазоне
задержек fs/400…fs/60; ZCR — доля смен знака на отсчёт.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"
FS = 16_000
FRAME_MS = 25.0
HOP_MS = 10.0
SEED = 10
PLAN: tuple[tuple[float, float], ...] = (
    (0.0, 0.30), (120.0, 0.40), (0.0, 0.25), (180.0, 0.50),
    (0.0, 0.30), (150.0, 0.35), (0.0, 0.30),
)


def synthesize_speech() -> np.ndarray:
    """Синтезирует псевдоречь по плану (F0, длительность)."""
    rng = np.random.default_rng(SEED)
    parts: list[np.ndarray] = []
    for f0, duration in PLAN:
        n = int(round(duration * FS))
        t = np.arange(n) / FS
        if f0 <= 0.0:
            parts.append(np.zeros(n))                 # пауза
            continue
        # Сумма гармоник с амплитудой 1/k даёт импульсный спектр голоса.
        harmonics = np.zeros(n)
        for k in range(1, 20):
            harmonics += np.sin(2.0 * np.pi * k * f0 * t) / k
        envelope = np.hanning(n) ** 0.3               # мягкая атака/затухание
        parts.append(harmonics * envelope)
    voice = np.concatenate(parts)
    voice += 0.005 * rng.standard_normal(voice.size)  # шум во всех сегментах
    voice *= 10.0 ** (-2.0 / 20.0) / np.max(np.abs(voice))  # пик −2 дБFS
    return voice


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Нарезает сигнал на кадры индексным массивом; возвращает (кадры, старты)."""
    n_frames = 1 + (x.size - frame_len) // hop
    starts = np.arange(n_frames) * hop
    indices = starts[:, None] + np.arange(frame_len)[None, :]
    return x[indices], starts


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Возвращает список полуинтервалов [start, end) истинных значений mask."""
    padded = np.r_[False, mask, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def estimate_f0(segment: np.ndarray, frame_len: int = 400, hop: int = 160) -> float:
    """Оценка F0 по усреднённой нормированной АКФ кадров.

    Усреднение АКФ по кадрам подавляет случайный шум и делает выбор лага
    устойчивым; диапазон задержек — fs/400…fs/60 (400…60 Гц).
    """
    frames, _ = frame_signal(segment, frame_len, hop)   # кадры сегмента
    min_lag = int(FS / 400.0)                           # минимальная задержка
    max_lag = int(FS / 60.0)                            # максимальная задержка
    ac_sum = np.zeros(frame_len)                        # сумма АКФ по кадрам
    for frame in frames:
        frame = frame * np.hamming(frame_len)            # окно Хэмминга, как при анализе
        frame = frame - np.mean(frame)                   # убираем постоянную составляющую
        ac = np.correlate(frame, frame, mode="full")[frame_len - 1:]
        ac_sum += ac / max(ac[0], 1e-12)                # нормируем каждый кадр
    ac_mean = ac_sum / max(len(frames), 1)              # средняя нормированная АКФ
    lag = min_lag + int(np.argmax(ac_mean[min_lag:max_lag + 1]))
    return FS / lag


def save_int16(name: str, x: np.ndarray, fs: int) -> None:
    """Сохраняет WAV int16 с ограничением."""
    n_clip = int(np.count_nonzero(np.abs(x) > 1.0))
    if n_clip:
        print(f"  ВНИМАНИЕ: обрезано {n_clip} отсчётов")
    wavfile.write(SOUNDS / name, fs,
                  np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16))


def main() -> None:
    """Синтезирует речь, выполняет VAD, считает F0/ZCR и строит графики."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    x = synthesize_speech()
    save_int16("voice.wav", x, FS)
    print(f"ex10: модель речи, {x.size / FS:.2f} с, пик "
          f"{20 * np.log10(np.max(np.abs(x))):.1f} дБFS")

    frame_len = int(FRAME_MS / 1000.0 * FS)           # 400 отсчётов
    hop = int(HOP_MS / 1000.0 * FS)                   # 160 отсчётов
    raw_frames, starts = frame_signal(x, frame_len, hop)
    window = np.hamming(frame_len)
    frames = raw_frames * window                       # окно Хэмминга
    energy_db = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    # ZCR считаем по исходным (не взвешенным) кадрам.
    zcr = np.mean(np.abs(np.diff(np.signbit(raw_frames).astype(np.int8), axis=1)), axis=1)
    threshold = float(np.max(energy_db) - 30.0)
    active = energy_db > threshold
    segments = runs(active)
    frame_times = starts / FS

    print(f"  кадры: {frame_len} отсч. ({FRAME_MS:.0f} мс), шаг {hop} отсч. "
          f"({HOP_MS:.0f} мс), всего {raw_frames.shape[0]}")
    print(f"  VAD: порог {threshold:.1f} дБ (максимум −30 дБ)")
    print("  сегменты (контроль 0.29–0.70 / 0.94–1.45 / 1.74–2.10):")
    f0_values: list[float] = []
    for k, (s, e) in enumerate(segments, start=1):
        t0 = frame_times[s]                            # начало первого активного кадра
        t1 = frame_times[e - 1] + hop / FS             # конец интервала последнего кадра
        segment = x[int(t0 * FS):int(t1 * FS)]
        f0 = estimate_f0(segment, frame_len, hop)
        f0_values.append(f0)
        print(f"    {k}: {t0:.2f}–{t1:.2f} с, длительность {t1 - t0:.2f} с, F0={f0:.1f} Гц")
    print(f"  F0 контроль: 120.3 / 179.8 / 150.9 Гц")

    zcr_voice = float(np.mean(zcr[active]))
    zcr_pause = float(np.mean(zcr[~active]))
    print(f"  ZCR: паузы {zcr_pause:.3f} (контроль ≈0.5), "
          f"слоги {zcr_voice:.3f} (контроль ≈0.03)")

    # График: сигнал с VAD, энергия, ZCR и пример автокорреляции.
    fig, axes = plt.subplots(4, 1, figsize=(11, 10))
    t = np.arange(x.size) / FS
    axes[0].plot(t, x, "k-", linewidth=0.5)
    for s, e in segments:
        axes[0].axvspan(frame_times[s], frame_times[e - 1] + hop / FS,
                        color="0.85", zorder=0)
    axes[0].set_xlabel("Время, с")
    axes[0].set_ylabel("Амплитуда, отн. ед.")
    axes[0].set_title("Модель речи и сегменты VAD (серые области)")
    axes[1].plot(frame_times, energy_db, "k-")
    axes[1].axhline(threshold, color="0.5", linestyle="--", label="порог −30 дБ")
    axes[1].set_xlabel("Время, с")
    axes[1].set_ylabel("Энергия кадра, дБ")
    axes[1].set_title("Энергия кадров")
    axes[1].legend()
    axes[2].plot(frame_times, zcr, "k-")
    axes[2].set_xlabel("Время, с")
    axes[2].set_ylabel("ZCR, отн. ед.")
    axes[2].set_title("Частота переходов через ноль")
    # Автокорреляция среднего слога (120 Гц).
    s, e = segments[0]
    seg = x[int((frame_times[s] + 0.05) * FS):int((frame_times[e - 1] + hop / FS - 0.05) * FS)]
    seg = seg - np.mean(seg)
    ac = np.correlate(seg, seg, mode="full")[seg.size - 1:]
    ac /= np.max(ac)
    lags = np.arange(ac.size)
    axes[3].plot(lags, ac, "k-")
    axes[3].set_xlim(0, 300)
    axes[3].set_xlabel("Задержка, отсчёты")
    axes[3].set_ylabel("Норм. АКФ")
    axes[3].set_title(f"АКФ первого слога: F0={f0_values[0]:.1f} Гц")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ex10_speech.png", dpi=150)
    plt.close(fig)
    print(f"  файл: {SOUNDS / 'voice.wav'}")
    print(f"  график: {FIGURES / 'ex10_speech.png'}")


if __name__ == "__main__":
    main()
