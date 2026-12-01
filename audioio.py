"""audioio.py — чтение, проверка и запись звука; паспорт сигнала.

Модуль приводит любой входной файл к моно float64 в диапазоне [-1, 1],
сохраняет исходные сведения (fs, разрядность, каналы) и формирует
текстовый отчёт.  Для WAV используется scipy (точное сохранение dtype),
для FLAC/OGG — soundfile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

import audioutils as au


@dataclass
class AudioData:
    """Паспорт и отсчёты загруженного сигнала."""

    path: Path
    fs: int
    x: np.ndarray
    dtype: str
    channels: int
    bit_depth: str
    duration: float
    peak: float
    rms: float
    peak_db: float
    rms_db: float
    crest: float
    n_clipped: int
    notes: list[str] = field(default_factory=list)

    def metadata_lines(self) -> list[str]:
        """Возвращает строки паспорта для консоли и txt-отчёта."""
        return [
            f"Файл:          {self.path}",
            f"Частота:       {self.fs} Гц",
            f"Разрядность:   {self.bit_depth} (dtype={self.dtype})",
            f"Каналов:       {self.channels} (обработано как моно)",
            f"Длительность:  {self.duration:.3f} с ({self.x.size} отсчётов)",
            f"Пик:           {self.peak_db:.2f} дБFS (амплитуда {self.peak:.4f})",
            f"RMS:           {self.rms_db:.2f} дБFS",
            f"Пик-фактор:    {self.crest:.2f} ({20 * np.log10(max(self.crest, 1e-12)):.1f} дБ)",
            f"Клиппинг:      {'ДА' if self.n_clipped else 'нет'} "
            f"({self.n_clipped} отсчётов с |x| ≥ 0.9999)",
        ]


def _bit_depth(path: Path, dtype: str) -> str:
    """Определяет человекочитаемую разрядность по метаданным soundfile."""
    try:
        info = sf.info(path)
        subtype = info.subtype
        mapping = {
            "PCM_S8": "8 бит", "PCM_U8": "8 бит", "PCM_16": "16 бит",
            "PCM_24": "24 бита", "PCM_32": "32 бита", "FLOAT": "32 бит float",
            "DOUBLE": "64 бит float", "VORBIS": "Vorbis (float)",
            "FLAC": "FLAC", "MPEG_LAYER_III": "MP3",
        }
        return mapping.get(subtype, subtype)
    except Exception:
        if dtype.startswith("int"):
            return f"{np.dtype(dtype).itemsize * 8} бит"
        if dtype.startswith("float"):
            return f"{np.dtype(dtype).itemsize * 8} бит float"
        return dtype


def read_audio(path: str | Path, *, warn_long: bool = True) -> AudioData:
    """Читает файл, проверяет корректность и возвращает AudioData.

    Ошибки: FileNotFoundError, ValueError (пустой/битый/нечисловой сигнал),
    RuntimeError (неподдерживаемый формат).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"входной файл не найден: {path}")
    if not path.is_file():
        raise ValueError(f"ожидался файл, получено: {path}")
    if path.suffix.lower() not in {".wav", ".flac", ".ogg"}:
        raise ValueError(f"неподдерживаемый формат {path.suffix}; нужен WAV/FLAC/OGG")
    try:
        fs, x, dtype, channels = au.load(path)
    except Exception as exc:
        raise RuntimeError(f"не удалось прочитать {path}: {exc}") from exc

    x = np.asarray(x, dtype=np.float64)
    if fs <= 0:
        raise ValueError(f"некорректная частота дискретизации: {fs}")
    if x.size == 0:
        raise ValueError(f"файл не содержит отсчётов: {path}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"сигнал содержит NaN/Inf: {path}")
    if np.max(np.abs(x)) > 1.5:
        raise ValueError("сигнал вышел далеко за диапазон [-1, 1]; проверьте формат")

    duration = x.size / fs
    peak = float(np.max(np.abs(x)))
    rms_value = au.rms(x)
    n_clipped = int(np.count_nonzero(np.abs(x) >= 0.9999))
    notes: list[str] = []
    if warn_long and duration > 600.0:
        notes.append("ВНИМАНИЕ: файл длиннее 10 мин; обработка sosfiltfilt "
                     "потребует много памяти — рекомендуется разбить на блоки")
        print(notes[-1])
    if peak > 1.0:
        notes.append("ВНИМАНИЕ: пик > 1.0 — возможна перегрузка исходной записи")
    return AudioData(
        path=path, fs=int(fs), x=x, dtype=dtype, channels=int(channels),
        bit_depth=_bit_depth(path, dtype), duration=duration,
        peak=peak, rms=rms_value,
        peak_db=float(au.db(max(peak, 1e-12))),
        rms_db=float(au.db(max(rms_value, 1e-12))),
        crest=peak / max(rms_value, 1e-12), n_clipped=n_clipped, notes=notes,
    )


def save_audio(path: str | Path, x: np.ndarray, fs: int, *,
               normalize: bool = False, subtype: str = "PCM_16") -> dict:
    """Сохраняет результат, делегируя контроль переполнения audioutils.save."""
    return au.save(path, x, fs, normalize=normalize, subtype=subtype)


def write_report(path: str | Path, lines: list[str]) -> Path:
    """Записывает txt-отчёт в UTF-8 и возвращает путь."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def infer_reference(path: Path, explicit: str | None) -> Path | None:
    """Ищет эталон: явный --reference или соседний файл *_clean.wav."""
    if explicit:
        ref = Path(explicit)
        if not ref.exists():
            raise FileNotFoundError(f"эталон не найден: {ref}")
        return ref
    name = path.name
    for marker in ("_hum", "_noisy", "_mix"):
        if marker in name:
            candidate = path.with_name(name.replace(marker, "_clean", 1))
            if candidate.exists():
                return candidate
    return None
