"""ex01_generate.py — синтез тестовых сигналов (этап 1, пример 1).

Создаёт в каталоге sounds/ четыре файла:
  tone.wav   — чистый тон 440 Гц;
  chord.wav  — аккорд 262 + 330 + 392 Гц;
  chirp.wav  — линейная частотная модуляция 100 → 4000 Гц;
  noisy.wav  — тон 440 Гц + белый шум + фон 50 Гц.

Все сигналы записываются в 16-битный PCM с обязательным ограничением
(clip) диапазона [-1, 1], иначе при приведении к int16 происходит
переполнение и «заворот» фазы — слышимые щелчки.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-режим: графики сохраняются в файлы
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

FS: int = 16_000                 # частота дискретизации, Гц
DUR: float = 2.0                 # длительность всех сигналов, с
SEED: int = 19                   # фиксированное зерно для воспроизводимости
SOUNDS = Path(__file__).resolve().parent / "sounds"
FIGURES = Path(__file__).resolve().parent / "figures"


def save_int16(name: str, signal: np.ndarray, fs: int = FS) -> None:
    """Сохраняет сигнал в WAV как int16 с обязательным ограничением [-1, 1].

    Параметры
    ----------
    name : str
        Имя файла внутри каталога sounds/.
    signal : np.ndarray
        Вещественный сигнал в диапазоне примерно [-1, 1].
    fs : int
        Частота дискретизации, Гц.
    """
    raw_peak = float(np.max(np.abs(signal)))              # пик до ограничения
    clipped = np.clip(signal, -1.0, 1.0)                  # защита от переполнения
    n_clipped = int(np.count_nonzero(np.abs(signal) > 1.0))  # сколько отсчётов обрезано
    data = np.rint(clipped * 32767.0).astype(np.int16)    # перевод в целые 16 бит
    wavfile.write(SOUNDS / name, fs, data)                 # запись PCM WAV
    print(f"  {name:<12} peak={raw_peak:.3f}  "
          f"обрезано={n_clipped}  samples={data.size}")


def main() -> None:
    """Синтезирует сигналы, печатает контрольные пики и строит обзорный график."""
    SOUNDS.mkdir(parents=True, exist_ok=True)              # создаём каталог при необходимости
    FIGURES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)                     # генератор с фиксированным seed
    n = int(FS * DUR)                                     # число отсчётов
    t = np.arange(n, dtype=np.float64) / FS                # ось времени, с

    # 1. Чистый тон 440 Гц (нота «ля» первой октавы).
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

    # 2. Аккорд: три синусоиды равной амплитуды, нормированные на 3.
    chord = (np.sin(2.0 * np.pi * 262.0 * t)
             + np.sin(2.0 * np.pi * 330.0 * t)
             + np.sin(2.0 * np.pi * 392.0 * t)) / 3.0

    # 3. Линейный ЛЧМ 100 → 4000 Гц.  Мгновенная частота f(t)=f0+k*t,
    #    поэтому фаза — интеграл частоты: 2*pi*(f0*t + k*t^2/2).
    #    Ошибочная запись 2*pi*f(t)*t даёт неверный закон изменения частоты.
    f0, f1 = 100.0, 4000.0
    k = (f1 - f0) / DUR                                   # скорость изменения частоты, Гц/с
    phase = 2.0 * np.pi * (f0 * t + k * t * t / 2.0)       # корректная фаза ЛЧМ
    chirp = 0.5 * np.sin(phase)

    # 4. Тон + белый шум (sigma=0.1) + фон 50 Гц (амплитуда 0.2).
    noisy = (tone
             + 0.1 * rng.standard_normal(n)
             + 0.2 * np.sin(2.0 * np.pi * 50.0 * t))

    print("ex01: синтез сигналов, fs=16000 Гц, длительность 2 с")
    print("Пики (контроль: 0.500 / 0.995 / 0.500 / 1.026):")
    save_int16("tone.wav", tone)
    save_int16("chord.wav", chord)
    save_int16("chirp.wav", chirp)
    save_int16("noisy.wav", noisy)

    # Обзорный график: все четыре сигнала в одинаковых осях.
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    for ax, signal, title in zip(
        axes,
        (tone, chord, chirp, noisy),
        ("Тон 440 Гц", "Аккорд 262/330/392 Гц", "ЛЧМ 100–4000 Гц", "Тон + шум + фон 50 Гц"),
    ):
        ax.plot(t, signal, "k-", linewidth=0.7)
        ax.set_title(title)
        ax.set_ylabel("Амплитуда, отн. ед.")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Время, с")
    fig.tight_layout()
    fig.savefig(FIGURES / "ex01_signals.png", dpi=150)
    plt.close(fig)
    print(f"  график: {FIGURES / 'ex01_signals.png'}")


if __name__ == "__main__":
    main()
