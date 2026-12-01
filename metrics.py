"""metrics.py — метрики качества варианта 1.

Считаются:
  * пик/RMS/пик-фактор и клиппинг;
  * SNR относительно известного эталона (полный и без краёв 0.1 с);
  * подавление каждой гармоники фона 50…500 Гц;
  * сохранение речевой полосы 300–3400 Гц.

Подавление гармоники измеряется проекцией на точную частоту (метод
двух квадратур) на целом числе периодов — это устойчивее интерполяции
по бинам БПФ при коротких записях.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import audioutils as au


@dataclass
class QualityMetrics:
    """Набор метрик одного прогона."""

    snr_before_db: float | None
    snr_after_db: float | None
    snr_before_steady_db: float | None
    snr_after_steady_db: float | None
    snr_gain_db: float | None
    suppress_min_db: float | None
    suppress_mean_db: float | None
    suppress_per_harmonic: dict[float, float] = field(default_factory=dict)
    retention_db: float | None = None
    peak_before_db: float = 0.0
    peak_after_db: float = 0.0
    rms_before_db: float = 0.0
    rms_after_db: float = 0.0
    crest_before: float = 0.0
    crest_after: float = 0.0
    n_clipped_before: int = 0
    n_clipped_after: int = 0


def levels(x: np.ndarray) -> tuple[float, float, float, int]:
    """Возвращает (пик дБFS, RMS дБFS, пик-фактор, число клиппированных)."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = au.rms(x)
    return (float(au.db(max(peak, 1e-12))), float(au.db(max(rms, 1e-12))),
            peak / max(rms, 1e-12), int(np.count_nonzero(np.abs(x) >= 0.9999)))


def tone_amplitude(x: np.ndarray, fs: int, f: float, margin_sec: float = 0.1) -> float:
    """Амплитуда синусоиды на частоте f (двухквадратурная проекция).

    Берётся центральный фрагмент, по возможности целое число периодов f.
    """
    x = np.asarray(x, dtype=np.float64)
    m = int(margin_sec * fs)
    if x.size > 2 * m + int(fs / f) * 2:
        seg = x[m:x.size - m]
    else:
        seg = x
    if seg.size < 16:
        return 0.0
    seg = seg - np.mean(seg)
    # Обрезаем до целого числа периодов, чтобы синусоида и косинусоида
    # были ортогональны на интервале анализа.
    period = fs / f
    n_periods = int(seg.size / period)
    if n_periods >= 1:
        seg = seg[:int(n_periods * period)]
    n = seg.size
    t = np.arange(n, dtype=np.float64) / fs
    c = 2.0 / n * np.sum(seg * np.cos(2.0 * np.pi * f * t))
    s = 2.0 / n * np.sum(seg * np.sin(2.0 * np.pi * f * t))
    return float(np.hypot(c, s))


def band_energy(x: np.ndarray, fs: int, lo: float, hi: float) -> float:
    """Энергия сигнала в полосе lo…hi Гц по спектру с окном Ханна."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    w = np.hanning(n)
    spec = np.fft.rfft(x * w)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    mask = (freqs >= lo) & (freqs <= hi)
    return float(np.sum(np.abs(spec[mask]) ** 2))


def evaluate(reference: np.ndarray | None, mixture: np.ndarray,
             filtered: np.ndarray, fs: int, harmonics: tuple[float, ...],
             margin_sec: float = 0.1, speech_band: tuple[float, float] = (300.0, 3400.0)) -> QualityMetrics:
    """Считает полный набор метрик до/после обработки."""
    n = min(mixture.size, filtered.size)
    mix = mixture[:n]
    out = filtered[:n]
    ref = reference[:n] if reference is not None else None
    margin = int(margin_sec * fs)

    peak_b, rms_b, crest_b, clip_b = levels(mix)
    peak_a, rms_a, crest_a, clip_a = levels(out)
    snr_b = snr_a = snr_bs = snr_as = gain = None
    if ref is not None:
        snr_b = au.snr_db(ref, mix)
        snr_a = au.snr_db(ref, out)
        if n > 2 * margin + 2:
            snr_bs = au.snr_db(ref, mix, margin=margin)
            snr_as = au.snr_db(ref, out, margin=margin)
        gain = snr_a - snr_b

    suppress: dict[float, float] = {}
    for f in harmonics:
        if f >= fs / 2.0:
            continue
        if ref is not None:
            before = mix - ref
            after = out - ref
        else:
            before = mix
            after = out
        a_before = tone_amplitude(before, fs, f, margin_sec=margin_sec)
        a_after = tone_amplitude(after, fs, f, margin_sec=margin_sec)
        suppress[f] = float(20.0 * np.log10(max(a_before, 1e-12) / max(a_after, 1e-12)))
        suppress[f] = float(np.clip(suppress[f], -20.0, 120.0))
    values = np.array(list(suppress.values())) if suppress else np.array([])

    retention = None
    if ref is not None:
        e_ref = band_energy(ref, fs, *speech_band)
        e_out = band_energy(out, fs, *speech_band)
        retention = float(10.0 * np.log10(max(e_out, 1e-30) / max(e_ref, 1e-30)))

    return QualityMetrics(
        snr_before_db=snr_b, snr_after_db=snr_a,
        snr_before_steady_db=snr_bs, snr_after_steady_db=snr_as,
        snr_gain_db=gain,
        suppress_min_db=float(np.min(values)) if values.size else None,
        suppress_mean_db=float(np.mean(values)) if values.size else None,
        suppress_per_harmonic=suppress, retention_db=retention,
        peak_before_db=peak_b, peak_after_db=peak_a,
        rms_before_db=rms_b, rms_after_db=rms_a,
        crest_before=crest_b, crest_after=crest_a,
        n_clipped_before=clip_b, n_clipped_after=clip_a,
    )


def suppression_of_hum(hum: np.ndarray, filtered_hum: np.ndarray, fs: int,
                       harmonics: tuple[float, ...], margin_sec: float = 0.1) -> dict[float, float]:
    """Подавление гармоник, измеренное на выделенном фоне.

    Это «чистое» подавление помехи: речь в измерении не участвует, поэтому
    метрика не маскируется гармониками полезного сигнала.  Для каждой
    гармоники сравниваются амплитуды до и после фильтрации фона.
    """
    result: dict[float, float] = {}
    for f in harmonics:
        if f >= fs / 2.0:
            continue
        before = tone_amplitude(hum, fs, f, margin_sec=margin_sec)
        after = tone_amplitude(filtered_hum, fs, f, margin_sec=margin_sec)
        value = 20.0 * np.log10(max(before, 1e-12) / max(after, 1e-12))
        result[f] = float(np.clip(value, -20.0, 120.0))
    return result


def set_suppression(metrics: QualityMetrics, suppression: dict[float, float]) -> None:
    """Подменяет подавление в наборе метрик на измеренное по фону."""
    metrics.suppress_per_harmonic = suppression
    values = np.array(list(suppression.values())) if suppression else np.array([])
    metrics.suppress_min_db = float(np.min(values)) if values.size else None
    metrics.suppress_mean_db = float(np.mean(values)) if values.size else None


def metrics_lines(m: QualityMetrics) -> list[str]:
    """Форматирует метрики в строки txt-отчёта."""
    def fmt(value: float | None, unit: str = "дБ", digits: int = 2) -> str:
        return "—" if value is None else f"{value:.{digits}f} {unit}"

    lines = [
        f"SNR до:                 {fmt(m.snr_before_db)}",
        f"SNR после:              {fmt(m.snr_after_db)}",
        f"Выигрыш SNR:            {fmt(m.snr_gain_db)}",
        f"SNR до (без краёв):     {fmt(m.snr_before_steady_db)}",
        f"SNR после (без краёв):  {fmt(m.snr_after_steady_db)}",
        f"Подавление min/среднее: {fmt(m.suppress_min_db)} / {fmt(m.suppress_mean_db)}",
        f"Речевая полоса:         {fmt(m.retention_db)}",
        f"Пик до/после:           {fmt(m.peak_before_db)} / {fmt(m.peak_after_db)}",
        f"RMS до/после:           {fmt(m.rms_before_db)} / {fmt(m.rms_after_db)}",
        f"Пик-фактор до/после:    {m.crest_before:.2f} / {m.crest_after:.2f}",
        f"Клиппинг до/после:      {m.n_clipped_before} / {m.n_clipped_after}",
        "Подавление по гармоникам:",
    ]
    for f, value in m.suppress_per_harmonic.items():
        lines.append(f"  {f:5.0f} Гц: {value:6.1f} дБ")
    return lines
