"""processing.py — проектирование и применение фильтров варианта 1.

Ключевой алгоритм — каскад режекторных фильтров iirnotch на 50, 100, …,
500 Гц.  Каждый биквад переводится в SOS, каскад применяется одним
sosfiltfilt (нулевая фаза, удвоенное затухание, только offline).
Альтернатива — ФВЧ Баттерворта 150 Гц, который убирает только первые
три гармоники, но не 200…500 Гц.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.signal import (butter, iirnotch, sosfilt, sosfiltfilt, sosfreqz,
                          tf2sos)

import audioutils as au


@dataclass
class NotchDesign:
    """Параметры каскада режекторных фильтров."""

    fs: int
    harmonics: tuple[float, ...]
    q: float
    sos: np.ndarray
    description: str
    bandwidth_hz: tuple[float, ...] = field(default_factory=tuple)


@dataclass
class ProcessingResult:
    """Результат обработки: сигнал, параметры и время."""

    y: np.ndarray
    method: str
    params: dict[str, float | int | str]
    design_lines: list[str]
    elapsed_s: float
    sos: np.ndarray | None = None


def parse_harmonics(spec: str | list[float] | tuple[float, ...]) -> tuple[float, ...]:
    """Разбирает гармоники: '50:500:50' или '50,100,150'.

    Возвращает отсортированный кортеж без дублей.  Проверка Найквиста
    выполняется позже, когда известна fs.
    """
    if isinstance(spec, str):
        text = spec.strip()
        if ":" in text:
            parts = [float(p) for p in text.split(":")]
            if len(parts) != 3:
                raise ValueError("формат диапазона: начало:конец:шаг")
            start, stop, step = parts
            if step <= 0:
                raise ValueError("шаг гармоник должен быть положительным")
            values = np.arange(start, stop + step * 0.5, step)
        else:
            values = np.array([float(p) for p in text.split(",") if p.strip()])
    else:
        values = np.asarray(spec, dtype=np.float64)
    if values.size == 0:
        raise ValueError("список гармоник пуст")
    if np.any(values <= 0):
        raise ValueError("частоты гармоник должны быть положительными")
    return tuple(float(v) for v in np.unique(values))


def design_notch_cascade(fs: int, harmonics: tuple[float, ...], q: float) -> NotchDesign:
    """Проектирует каскад iirnotch и переводит его в SOS.

    Q — добротность: полоса режекции по −3 дБ равна f0/Q.  Чем больше Q,
    тем уже вырез и тем меньше вреда полезному сигналу, но длиннее
    переходной процесс и выше чувствительность к нестабильности частоты.
    """
    if fs <= 0:
        raise ValueError("fs должна быть положительной")
    if q <= 0:
        raise ValueError("Q должно быть положительным")
    if not harmonics:
        raise ValueError("не заданы гармоники фона")
    for f in harmonics:
        if f >= fs / 2.0:
            raise ValueError(
                f"гармоника {f:.1f} Гц не ниже частоты Найквиста {fs / 2:.1f} Гц; "
                f"уменьшите число гармоник или повысьте fs")
    blocks = []
    for f in harmonics:
        b, a = iirnotch(f, q, fs=fs)                   # биквад-режектор
        blocks.append(tf2sos(b, a))                    # устойчивая форма SOS
    sos = np.vstack(blocks)
    bandwidth = tuple(f / q for f in harmonics)
    description = (f"каскад iirnotch: {len(harmonics)} биквадов, "
                   f"Q={q:g}, полосы −3 дБ {bandwidth[0]:.2f}…{bandwidth[-1]:.2f} Гц")
    return NotchDesign(fs=fs, harmonics=harmonics, q=q, sos=sos,
                       description=description, bandwidth_hz=bandwidth)


def design_highpass(fs: int, fc: float, order: int = 4) -> np.ndarray:
    """Проектирует ФВЧ Баттерворта в форме SOS с проверкой Найквиста."""
    if fs <= 0:
        raise ValueError("fs должна быть положительной")
    if order < 1:
        raise ValueError("порядок фильтра должен быть ≥ 1")
    if not 0.0 < fc < fs / 2.0:
        raise ValueError(
            f"fc={fc:.1f} Гц должна быть в диапазоне (0, {fs / 2:.1f}) Гц")
    return butter(order, fc, btype="highpass", fs=fs, output="sos")


def apply_sos(x: np.ndarray, sos: np.ndarray, *, zero_phase: bool = True) -> np.ndarray:
    """Применяет SOS-фильтр; для filtfilt проверяет достаточную длину сигнала."""
    x = np.asarray(x, dtype=np.float64)
    if zero_phase:
        try:
            return sosfiltfilt(sos, x)
        except ValueError as exc:
            print(f"  ПРЕДУПРЕЖДЕНИЕ: sosfiltfilt невозможен ({exc}); "
                  f"используется sosfilt (ненулевая фаза)")
    return sosfilt(sos, x)


def frequency_response(sos: np.ndarray, fs: int, worN: int = 65536) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (частоты, АЧХ в дБ) для SOS-каскада."""
    f, h = sosfreqz(sos, worN=worN, fs=fs)
    return f, np.asarray(au.db(h))


def attenuation_at(freqs: np.ndarray, db: np.ndarray, f: float) -> float:
    """Интерполирует затухание на частоте f (дБ)."""
    return float(np.interp(f, freqs, db))


def design_lines(design: NotchDesign | None, hp_sos: np.ndarray | None,
                 fs: int, harmonics: tuple[float, ...]) -> list[str]:
    """Формирует текстовое описание АЧХ фильтров и затуханий."""
    lines: list[str] = []
    if design is not None:
        f, db = frequency_response(design.sos, fs)
        lines.append("Фильтр: " + design.description)
        lines.append("  гармоника, Гц | затухание, дБ | полоса −3 дБ, Гц")
        for h, bw in zip(design.harmonics, design.bandwidth_hz):
            # На самой частоте режекции АЧХ теоретически равна нулю; считаем
            # точное значение sosfreqz и ограничиваем снизу −120 дБ.
            _, h_exact = sosfreqz(design.sos, worN=np.array([2.0 * np.pi * h / fs]))
            att = max(float(au.db(h_exact[0])), -120.0)
            lines.append(f"  {h:12.1f} | {att:13.1f} | {bw:15.2f}")
    if hp_sos is not None:
        f, db = frequency_response(hp_sos, fs)
        lines.append("Фильтр: ФВЧ Баттерворта 4-го порядка, fc=150 Гц, SOS")
        for h in harmonics:
            lines.append(f"  {h:12.1f} | {attenuation_at(f, db, h):13.1f} | —")
    return lines


def process_signal(x: np.ndarray, fs: int, method: str, *,
                   q: float = 30.0, harmonics: tuple[float, ...] = (),
                   hp_fc: float = 150.0, order: int = 4) -> ProcessingResult:
    """Выполняет выбранный метод обработки и возвращает результат."""
    t0 = perf_counter()
    design: NotchDesign | None = None
    hp_sos: np.ndarray | None = None
    used_sos: np.ndarray
    if method == "notch":
        design = design_notch_cascade(fs, harmonics, q)
        y = apply_sos(x, design.sos, zero_phase=True)
        used_sos = design.sos
        params: dict[str, float | int | str] = {
            "method": "notch", "q": q, "harmonics": ",".join(f"{h:g}" for h in harmonics),
            "harmonics_count": len(harmonics), "zero_phase": "sosfiltfilt",
        }
    elif method == "highpass":
        hp_sos = design_highpass(fs, hp_fc, order)
        y = apply_sos(x, hp_sos, zero_phase=True)
        used_sos = hp_sos
        params = {"method": "highpass", "hp_fc": hp_fc, "order": order,
                  "zero_phase": "sosfiltfilt"}
    else:
        raise ValueError(f"неизвестный метод обработки: {method}")
    elapsed = perf_counter() - t0
    lines = design_lines(design, hp_sos, fs, harmonics)
    return ProcessingResult(y=y, method=method, params=params,
                            design_lines=lines, elapsed_s=elapsed, sos=used_sos)


def detect_hum(x: np.ndarray, fs: int, f0: float = 50.0,
               n_harmonics: int = 10, threshold_db: float = 10.0) -> list[tuple[float, float]]:
    """Ищет гармоники фона: пик выше локального фона на threshold_db.

    Возвращает список (частота, превышение над медианой соседних бинов).
    """
    freqs, mag, sdb = au.spectrum(x, fs, n_fft=min(x.size, 16384))
    found: list[tuple[float, float]] = []
    for k in range(1, n_harmonics + 1):
        f = k * f0
        if f >= fs / 2.0:
            break
        j = int(np.argmin(np.abs(freqs - f)))
        left = max(0, j - 12)
        right = min(freqs.size, j + 13)
        local = np.r_[sdb[left:max(left, j - 2)], sdb[min(right, j + 3):right]]
        floor = float(np.median(local)) if local.size else float(np.min(sdb))
        excess = float(sdb[j] - floor)
        if excess >= threshold_db:
            found.append((f, excess))
    return found
