"""main.py — CLI лабораторной работы №19, вариант 1.

 Конвейер:
   чтение/проверка → предобработка (моно, float) → анализ →
   обработка (каскад iirnotch или ФВЧ) → метрики → сохранение.

Примеры:
  python main.py --input data --method make-demo --output output
  python main.py --input data/synth_speech_hum.wav --output output \
         --method notch --q 30 --harmonics 50:500:50
  python main.py --input data/real_speech_hum.wav --output output \
         --method highpass --hp-fc 150
  python main.py --input data --output output --method sweep \
         --q-values 10,30,60 --levels -20,-10,0
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import audioutils as au
import audioio
import metrics as mt
import plots
import processing as pr
import synth


EXIT_OK = 0
EXIT_NOT_FOUND = 2
EXIT_BAD_INPUT = 3
EXIT_READ = 4
EXIT_WRITE = 5


def build_parser() -> argparse.ArgumentParser:
    """Создаёт парсер командной строки с русскими подсказками."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="ЦОС на Python: подавление фона 50 Гц с гармониками (вариант 1)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", help="входной файл WAV/FLAC/OGG или каталог")
    parser.add_argument("--output", default="output", help="каталог результатов")
    parser.add_argument("--method", default="analyze",
                        choices=["analyze", "notch", "highpass", "sweep", "make-demo"],
                        help="режим работы")
    parser.add_argument("--reference", help="эталонный чистый файл для SNR")
    parser.add_argument("--q", type=float, default=30.0, help="добротность режекторов")
    parser.add_argument("--harmonics", default="50:500:50",
                        help="гармоники: начало:конец:шаг или список через запятую")
    parser.add_argument("--hp-fc", type=float, default=150.0, help="срез ФВЧ, Гц")
    parser.add_argument("--order", type=int, default=4, help="порядок ФВЧ Баттерворта")
    parser.add_argument("--levels", default="-20,-10,0",
                        help="уровни фона в дБ относительно RMS речи (часть В)")
    parser.add_argument("--q-values", default="10,30,60",
                        help="значения Q для части В")
    parser.add_argument("--normalize", action="store_true",
                        help="пиковая нормировка перед записью (с предупреждением)")
    parser.add_argument("--seed", type=int, default=synth.SEED_HUM,
                        help="seed для фаз гармоник фона")
    return parser


def _header(title: str, width: int = 78) -> list[str]:
    """Формирует заголовок отчёта."""
    return ["=" * width, title, "=" * width]


def _print_metadata(audio: audioio.AudioData) -> None:
    """Печатает паспорт сигнала в консоль."""
    for line in audio.metadata_lines():
        print("  " + line)


def _top_peaks(x: np.ndarray, fs: int, n_fft: int = 4096, count: int = 8) -> list[tuple[float, float]]:
    """Возвращает count сильнейших спектральных пиков (Гц, дБ)."""
    from scipy.signal import find_peaks
    freqs, _, sdb = au.spectrum(x, fs, n_fft=min(n_fft, x.size))
    if sdb.size < 4:
        return []
    top = float(np.max(sdb))
    distance = max(2, int(30.0 / max(freqs[1] - freqs[0], 1e-6)))
    peaks, _ = find_peaks(sdb, height=top - 45.0, distance=distance)
    if peaks.size == 0:
        return []
    strongest = peaks[np.argsort(sdb[peaks])[-count:]][::-1]
    return [(float(freqs[i]), float(sdb[i])) for i in strongest]


def run_analysis(path: Path, args: argparse.Namespace, out_dir: Path) -> None:
    """Часть А: паспорт, спектр, спектрограмма и описание составляющих."""
    audio = audioio.read_audio(path)
    print(f"\n[analyze] {path.name}")
    _print_metadata(audio)
    hum = pr.detect_hum(audio.x, audio.fs, f0=50.0,
                        n_harmonics=len(pr.parse_harmonics(args.harmonics)))
    peaks = _top_peaks(audio.x, audio.fs)
    lines = _header(f"АНАЛИЗ СИГНАЛА: {path.name}")
    lines += audio.metadata_lines()
    lines.append("\nОбнаруженные спектральные пики (Гц / дБ):")
    lines += [f"  {f:8.1f} Гц  {level:7.1f} дБ" for f, level in peaks]
    lines.append("\nГармоники фона 50 Гц (превышение над локальным фоном):")
    if hum:
        lines += [f"  {f:5.0f} Гц: +{excess:.1f} дБ" for f, excess in hum]
    else:
        lines.append("  не обнаружены (порог 10 дБ)")
    lines.append("\nИнтерпретация:")
    if hum:
        lines.append("  * низкочастотный фон 50 Гц и гармоники до 500 Гц — источник наводки;")
    lines.append("  * речевые форманты и основной тон лежат примерно в 80–3400 Гц;")
    lines.append("  * широкополосные участки соответствуют шумным согласным и паузам;")
    lines.append("  * для подавления фона нужен каскад узких режекторных фильтров.")
    if audio.n_clipped:
        lines.append("  * ВНИМАНИЕ: обнаружен клиппинг исходной записи.")
    txt_path = out_dir / f"{path.stem}_analysis.txt"
    audioio.write_report(txt_path, lines)
    png_path = out_dir / f"{path.stem}_analysis.png"
    plots.overview(audio.x, audio.fs, png_path,
                   f"Анализ: {path.name} (fs={audio.fs} Гц)")
    print(f"  гармоник фона: {len(hum)}; отчёт: {txt_path}")
    print(f"  график: {png_path}")


def _evaluate_pair(reference: audioio.AudioData | None, audio: audioio.AudioData,
                   y: np.ndarray, harmonics: tuple[float, ...]) -> mt.QualityMetrics:
    """Считает метрики с проверкой совпадения fs эталона."""
    if reference is not None and reference.fs != audio.fs:
        raise ValueError(
            f"fs эталона {reference.fs} Гц ≠ fs входа {audio.fs} Гц; "
            f"приведите файлы к одной частоте")
    return mt.evaluate(reference.x if reference else None, audio.x, y,
                       audio.fs, harmonics)


def _set_hum_suppression(metrics: mt.QualityMetrics, reference: audioio.AudioData | None,
                         audio: audioio.AudioData, method: str, args: argparse.Namespace,
                         harmonics: tuple[float, ...]) -> dict[float, float] | None:
    """Измеряет подавление на выделенном фоне и записывает его в metrics."""
    if reference is None:
        return None
    hum = audio.x - reference.x                     # добавленный фон (до фильтрации)
    hum_result = pr.process_signal(hum, audio.fs, method, q=args.q,
                                   harmonics=harmonics, hp_fc=args.hp_fc,
                                   order=args.order)
    suppression = mt.suppression_of_hum(hum, hum_result.y, audio.fs, harmonics)
    mt.set_suppression(metrics, suppression)
    return suppression


def _set_retention(metrics: mt.QualityMetrics, reference: audioio.AudioData | None,
                   method: str, args: argparse.Namespace,
                   harmonics: tuple[float, ...]) -> None:
    """Оценивает сохранение речевой полосы по фильтрации чистого эталона.

    Считать по смеси нельзя: остаточный фон 300…500 Гц завышает энергию.
    Поэтому эталон фильтруется тем же фильтром и сравнивается с исходным.
    """
    if reference is None:
        return
    filtered_ref = pr.process_signal(reference.x, reference.fs, method, q=args.q,
                                     harmonics=harmonics, hp_fc=args.hp_fc,
                                     order=args.order).y
    e0 = mt.band_energy(reference.x, reference.fs, 300.0, 3400.0)
    e1 = mt.band_energy(filtered_ref, reference.fs, 300.0, 3400.0)
    metrics.retention_db = float(10.0 * np.log10(max(e1, 1e-30) / max(e0, 1e-30)))


def _save_and_plot(audio: audioio.AudioData, result: pr.ProcessingResult,
                   metrics: mt.QualityMetrics, out_dir: Path, args: argparse.Namespace,
                   reference: audioio.AudioData | None) -> tuple[Path, Path, list[tuple[str, np.ndarray]]]:
    """Сохраняет WAV, сравнительный график и возвращает пути и кривые АЧХ."""
    stem = audio.path.stem
    wav_path = out_dir / f"{stem}_{result.method}.wav"
    audioio.save_audio(wav_path, result.y, audio.fs, normalize=args.normalize)
    png_path = out_dir / f"{stem}_{result.method}_before_after.png"
    plots.comparison(audio.x, result.y, audio.fs, png_path,
                     f"{stem}: {result.method}", snr_before=metrics.snr_before_db,
                     snr_after=metrics.snr_after_db,
                     reference=reference.x if reference else None)
    # АЧХ основного фильтра и альтернативы.
    curves: list[tuple[str, np.ndarray]] = []
    if result.sos is not None:
        curves.append((result.method, result.sos))
    return wav_path, png_path, curves


def run_filter(path: Path, args: argparse.Namespace, out_dir: Path) -> None:
    """Часть Б: обработка выбранным методом, метрики, сравнение с альтернативой."""
    audio = audioio.read_audio(path)
    print(f"\n[{args.method}] {path.name}")
    _print_metadata(audio)
    harmonics = pr.parse_harmonics(args.harmonics)
    reference: audioio.AudioData | None = None
    ref_path = audioio.infer_reference(path, args.reference)
    if ref_path is not None:
        reference = audioio.read_audio(ref_path)
        print(f"  эталон: {ref_path.name}")
    else:
        print("  эталон не задан: SNR не вычисляется, подавление — по выходу")

    result = pr.process_signal(audio.x, audio.fs, args.method, q=args.q,
                               harmonics=harmonics, hp_fc=args.hp_fc, order=args.order)
    metrics = _evaluate_pair(reference, audio, result.y, harmonics)
    _set_hum_suppression(metrics, reference, audio, args.method, args, harmonics)
    _set_retention(metrics, reference, args.method, args, harmonics)
    wav_path, png_path, curves = _save_and_plot(audio, result, metrics, out_dir, args, reference)

    # Альтернативный метод для сравнения (ФВЧ ↔ каскад режекторов).
    other_method = "highpass" if args.method == "notch" else "notch"
    other = pr.process_signal(audio.x, audio.fs, other_method, q=args.q,
                              harmonics=harmonics, hp_fc=args.hp_fc, order=args.order)
    other_metrics = _evaluate_pair(reference, audio, other.y, harmonics)
    _set_hum_suppression(other_metrics, reference, audio, other_method, args, harmonics)
    _set_retention(other_metrics, reference, other_method, args, harmonics)
    other_wav = out_dir / f"{audio.path.stem}_{other_method}.wav"
    audioio.save_audio(other_wav, other.y, audio.fs, normalize=args.normalize)

    if other.sos is not None:
        curves.append((other_method, other.sos))
    response_path = out_dir / f"{audio.path.stem}_{args.method}_response_compare.png"
    plots.filter_response(curves, audio.fs, response_path, harmonics,
                          f"АЧХ: {args.method} и {other_method}")
    for name, sos in curves:
        # Сохраняем также отдельные АЧХ для отчёта.
        plots.filter_response([(name, sos)], audio.fs,
                              out_dir / f"{audio.path.stem}_{name}_response.png",
                              harmonics, f"АЧХ: {name}")

    # Текстовый отчёт.
    lines = _header(f"ОТЧЁТ ОБРАБОТКИ: {audio.path.name}")
    lines += audio.metadata_lines()
    lines.append("\nПараметры обработки:")
    for key, value in result.params.items():
        lines.append(f"  {key}: {value}")
    lines.append(f"  эталон: {ref_path if ref_path else 'не задан'}")
    lines.append(f"  время обработки: {result.elapsed_s * 1000:.1f} мс")
    lines.append("\nМетрики:")
    lines += ["  " + line for line in mt.metrics_lines(metrics)]
    ok = metrics.suppress_min_db is not None and metrics.suppress_min_db >= 30.0
    lines.append(f"  условие подавления ≥30 дБ: "
                 f"{'ВЫПОЛНЕНО' if ok else 'НЕ ВЫПОЛНЕНО'}")
    lines.append("\nАЧХ фильтра:")
    lines += ["  " + line for line in result.design_lines]
    lines.append("\nСравнение с альтернативным методом:")
    def _fmt(value: float | None, unit: str = "дБ") -> str:
        return "—" if value is None else f"{value:.2f} {unit}"
    lines.append(f"  {other_method}: SNR {_fmt(other_metrics.snr_before_db)} → "
                 f"{_fmt(other_metrics.snr_after_db)}, "
                 f"min подавление {_fmt(other_metrics.suppress_min_db)}, "
                 f"речевая полоса {_fmt(other_metrics.retention_db)}")
    lines += ["  " + line for line in other.design_lines]
    lines.append("\nФайлы:")
    lines.append(f"  WAV: {wav_path}")
    lines.append(f"  WAV альтернативы: {other_wav}")
    lines.append(f"  график до/после: {png_path}")
    lines.append(f"  АЧХ: {response_path}")
    txt_path = out_dir / f"{audio.path.stem}_{result.method}.txt"
    audioio.write_report(txt_path, lines)

    def fmt(value: float | None, unit: str = "дБ") -> str:
        return "—" if value is None else f"{value:.1f} {unit}"

    print(f"  SNR: {fmt(metrics.snr_before_db)} → {fmt(metrics.snr_after_db)}; "
          f"min подавление {fmt(metrics.suppress_min_db)}; "
          f"речевая полоса {fmt(metrics.retention_db)}")
    print(f"  сравнение {other_method}: SNR → {fmt(other_metrics.snr_after_db)}, "
          f"min подавление {fmt(other_metrics.suppress_min_db)}")
    print(f"  WAV: {wav_path}")
    print(f"  отчёт: {txt_path}")
    print(f"  графики: {png_path}, {response_path}")


def _clean_files(input_path: Path, explicit_reference: str | None) -> list[Path]:
    """Находит чистые файлы для части В (по суффиксу _clean или эталону)."""
    if input_path.is_dir():
        files = sorted(input_path.glob("*.wav"))
        clean = [p for p in files if p.stem.endswith("_clean")]
        if clean:
            return clean
        hum = [p for p in files if "_hum" in p.stem]
        result = []
        for p in hum:
            if audioio.infer_reference(p, explicit_reference) is not None:
                result.append(p)
        if result:
            return result
        raise ValueError("в каталоге нет пар *_clean.wav / *_hum.wav для части В")
    if input_path.suffix.lower() != ".wav":
        raise ValueError("для части В нужен WAV-файл или каталог")
    if input_path.stem.endswith("_clean"):
        return [input_path]
    ref = audioio.infer_reference(input_path, explicit_reference)
    return [ref if ref is not None else input_path]


def _sweep_row(file: str, method: str, q: float | str, level: float,
               harmonics_count: int, metrics: mt.QualityMetrics,
               elapsed: float, fs: int, duration: float) -> dict:
    """Формирует одну строку CSV для части В."""
    return {
        "file": file,
        "method": method,
        "q": q,
        "level_db": level,
        "harmonics_count": harmonics_count,
        "snr_before_db": "" if metrics.snr_before_db is None else f"{metrics.snr_before_db:.3f}",
        "snr_after_db": "" if metrics.snr_after_db is None else f"{metrics.snr_after_db:.3f}",
        "snr_gain_db": "" if metrics.snr_gain_db is None else f"{metrics.snr_gain_db:.3f}",
        "suppress_min_db": "" if metrics.suppress_min_db is None else f"{metrics.suppress_min_db:.3f}",
        "suppress_mean_db": "" if metrics.suppress_mean_db is None else f"{metrics.suppress_mean_db:.3f}",
        "retention_db": "" if metrics.retention_db is None else f"{metrics.retention_db:.3f}",
        "peak_before_dbfs": f"{metrics.peak_before_db:.3f}",
        "peak_after_dbfs": f"{metrics.peak_after_db:.3f}",
        "processing_time_s": f"{elapsed:.4f}",
        "fs": fs,
        "duration_s": f"{duration:.3f}",
    }


def run_sweep(args: argparse.Namespace, out_dir: Path) -> None:
    """Часть В: Q × уровень фона × два файла; CSV, графики и рекомендации."""
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"входной путь не найден: {input_path}")
    q_values = au.parse_float_list(args.q_values)
    levels = au.parse_float_list(args.levels)
    if len(q_values) < 3 or len(levels) < 3:
        raise ValueError("для части В нужно ≥3 значений Q и ≥3 уровней фона")
    harmonics = pr.parse_harmonics(args.harmonics)
    clean_files = _clean_files(input_path, args.reference)
    rows: list[dict] = []
    print(f"\n[sweep] файлов: {len(clean_files)}, Q={q_values}, уровни={levels} дБ")
    for clean_path in clean_files:
        clean = audioio.read_audio(clean_path)
        print(f"  {clean_path.name}: fs={clean.fs} Гц, {clean.duration:.2f} с")
        for level in levels:
            mix, hum, info = synth.add_hum(clean.x, clean.fs, level_db=level,
                                           f0=harmonics[0], n_harmonics=len(harmonics),
                                           seed=args.seed)
            # Базовая линия: ФВЧ 150 Гц на том же уровне помехи.
            hp = pr.process_signal(mix, clean.fs, "highpass", hp_fc=args.hp_fc,
                                   order=args.order, harmonics=harmonics)
            m_hp = mt.evaluate(clean.x, mix, hp.y, clean.fs, harmonics)
            hp_hum = pr.process_signal(hum, clean.fs, "highpass", hp_fc=args.hp_fc,
                                       order=args.order, harmonics=harmonics)
            mt.set_suppression(m_hp, mt.suppression_of_hum(hum, hp_hum.y, clean.fs, harmonics))
            hp_clean = pr.process_signal(clean.x, clean.fs, "highpass", hp_fc=args.hp_fc,
                                         order=args.order, harmonics=harmonics)
            m_hp.retention_db = float(10.0 * np.log10(
                max(mt.band_energy(hp_clean.y, clean.fs, 300.0, 3400.0), 1e-30) /
                max(mt.band_energy(clean.x, clean.fs, 300.0, 3400.0), 1e-30)))
            rows.append(_sweep_row(clean_path.stem, "highpass", "",
                                   level, len(harmonics), m_hp, hp.elapsed_s,
                                   clean.fs, clean.duration))
            for q in q_values:
                result = pr.process_signal(mix, clean.fs, "notch", q=q,
                                           harmonics=harmonics)
                m = mt.evaluate(clean.x, mix, result.y, clean.fs, harmonics)
                hum_result = pr.process_signal(hum, clean.fs, "notch", q=q,
                                               harmonics=harmonics)
                mt.set_suppression(m, mt.suppression_of_hum(hum, hum_result.y,
                                                            clean.fs, harmonics))
                clean_result = pr.process_signal(clean.x, clean.fs, "notch", q=q,
                                                 harmonics=harmonics)
                m.retention_db = float(10.0 * np.log10(
                    max(mt.band_energy(clean_result.y, clean.fs, 300.0, 3400.0), 1e-30) /
                    max(mt.band_energy(clean.x, clean.fs, 300.0, 3400.0), 1e-30)))
                rows.append(_sweep_row(clean_path.stem, "notch", q, level,
                                       len(harmonics), m, result.elapsed_s,
                                       clean.fs, clean.duration))
                print(f"    {clean_path.stem} {level:+.0f} дБ Q={q:g}: "
                      f"SNR {m.snr_before_db:.1f}→{m.snr_after_db:.1f}, "
                      f"min подавл. {m.suppress_min_db:.1f}, "
                      f"речь {m.retention_db:.1f} дБ")

    csv_path = out_dir / "sweep.csv"
    fields = ["file", "method", "q", "level_db", "harmonics_count",
              "snr_before_db", "snr_after_db", "snr_gain_db",
              "suppress_min_db", "suppress_mean_db", "retention_db",
              "peak_before_dbfs", "peak_after_dbfs", "processing_time_s",
              "fs", "duration_s"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    plot_path = out_dir / "sweep_metrics.png"
    plots.sweep_metrics([r for r in rows if r["method"] == "notch"], plot_path)

    # Рекомендации по данным.
    notch_rows = [r for r in rows if r["method"] == "notch"]
    q_summary: dict[float, dict[str, float]] = {}
    for q in q_values:
        subset = [r for r in notch_rows if float(r["q"]) == q]
        if not subset:
            continue
        q_summary[q] = {
            "snr": float(np.mean([float(r["snr_after_db"]) for r in subset])),
            "supp": float(np.mean([float(r["suppress_min_db"]) for r in subset])),
            "ret": float(np.mean([float(r["retention_db"]) for r in subset])),
        }
    feasible = {q: v for q, v in q_summary.items() if v["supp"] >= 30.0}
    best_q = max(feasible, key=lambda q: feasible[q]["ret"]) if feasible else max(q_summary, key=lambda q: q_summary[q]["supp"])
    hp_rows = [r for r in rows if r["method"] == "highpass"]
    hp_min = float(np.mean([float(r["suppress_min_db"]) for r in hp_rows])) if hp_rows else float("nan")

    lines = _header("ЧАСТЬ В: ИССЛЕДОВАНИЕ ПАРАМЕТРОВ")
    lines.append(f"Файлы: {', '.join(p.name for p in clean_files)}")
    lines.append(f"Гармоники: {', '.join(f'{h:g}' for h in harmonics)} Гц")
    lines.append(f"Q: {q_values}; уровни фона: {levels} дБ отн. RMS речи")
    lines.append(f"CSV: {csv_path.name}; график: {plot_path.name}")
    lines.append("\nСредние по всем файлам и уровням:")
    lines.append("  Q    | SNR после, дБ | min подавл., дБ | речевая полоса, дБ")
    for q, v in sorted(q_summary.items()):
        lines.append(f"  {q:<4g} | {v['snr']:13.1f} | {v['supp']:15.1f} | {v['ret']:18.1f}")
    lines.append(f"\nФВЧ {args.hp_fc:g} Гц: среднее min подавление {hp_min:.1f} дБ — "
                 f"недостаточно для гармоник выше 150 Гц.")
    lines.append(f"Рекомендация: Q={best_q:g}. Узкие режекторы Q≥{best_q:g} дают "
                 f"подавление ≥30 дБ и минимально затрагивают речь; Q=10 шире "
                 f"вырезает соседние речевые составляющие, Q=60 требует точного "
                 f"совпадения частоты фона.")
    lines.append("Для реальных записей с нестабильной частотой сети 50±0.2 Гц "
                 "следует использовать Q=20…30 или адаптивную подстройку.")
    report_path = out_dir / "sweep_report.txt"
    audioio.write_report(report_path, lines)
    print(f"  CSV: {csv_path}")
    print(f"  график: {plot_path}")
    print(f"  отчёт: {report_path}")
    print(f"  рекомендация: Q={best_q:g}")


def run_make_demo(args: argparse.Namespace) -> None:
    """Создаёт синтетическую и реальную пары clean/hum для всех частей."""
    target = Path(args.input or "data")
    if target.suffix.lower() == ".wav":
        target = target.parent
    print(f"[make-demo] каталог данных: {target}")
    paths = synth.make_demo_dataset(target)
    for key, path in paths.items():
        print(f"  {key}: {path}")


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI; возвращает код 0 при успехе и ненулевой при ошибке."""
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.output)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.method == "make-demo":
            run_make_demo(args)
            return EXIT_OK
        if not args.input:
            parser.error("--input обязателен для выбранного метода")
        if args.method == "sweep":
            run_sweep(args, out_dir)
            return EXIT_OK

        input_path = Path(args.input)
        files = list(au.iter_audio_files(input_path))
        errors = 0
        for path in files:
            try:
                if args.method == "analyze":
                    run_analysis(path, args, out_dir)
                else:
                    run_filter(path, args, out_dir)
            except (ValueError, RuntimeError, FileNotFoundError) as exc:
                errors += 1
                print(f"  ОШИБКА {path.name}: {exc}", file=sys.stderr)
        return EXIT_OK if errors == 0 else EXIT_BAD_INPUT
    except FileNotFoundError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return EXIT_NOT_FOUND
    except ValueError as exc:
        print(f"ОШИБКА ПАРАМЕТРОВ: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except RuntimeError as exc:
        print(f"ОШИБКА ЧТЕНИЯ: {exc}", file=sys.stderr)
        return EXIT_READ
    except OSError as exc:
        print(f"ОШИБКА ЗАПИСИ: {exc}", file=sys.stderr)
        return EXIT_WRITE


if __name__ == "__main__":
    raise SystemExit(main())
