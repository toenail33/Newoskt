"""Проверка окружения лабораторной работы №19 «ЦОС на Python: обработка звука».

Скрипт не падает, если необязательная библиотека отсутствует: он печатает
понятное предупреждение и продолжает проверку.  Код возврата 0, если есть
обязательное ядро (numpy, scipy, matplotlib), иначе 1.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import shutil
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class PackageInfo:
    """Описание проверяемого пакета."""

    import_name: str          # имя для import
    dist_name: str            # имя для importlib.metadata
    required: bool            # обязателен ли пакет
    purpose: str              # зачем нужен


PACKAGES: tuple[PackageInfo, ...] = (
    PackageInfo("numpy", "numpy", True, "векторные вычисления и БПФ"),
    PackageInfo("scipy", "scipy", True, "фильтры, спектрограммы, WAV"),
    PackageInfo("matplotlib", "matplotlib", True, "графики"),
    PackageInfo("soundfile", "soundfile", False, "чтение/запись звука (libsndfile)"),
    PackageInfo("sounddevice", "sounddevice", False, "вывод звука в реальном времени"),
    PackageInfo("librosa", "librosa", False, "эталонные MFCC и сравнение"),
    PackageInfo("docx", "python-docx", False, "генерация отчёта .docx"),
)


def package_version(info: PackageInfo) -> str | None:
    """Возвращает версию пакета или None, если пакет не установлен.

    Сначала проверяется фактический импорт, затем метаданные.  Такой порядок
    ловит и сломанные установки, и пакеты без корректных метаданных.
    """
    try:
        module = importlib.import_module(info.import_name)  # проверяем импорт
        version = getattr(module, "__version__", None)       # быстрый путь
        if version:
            return str(version)
    except Exception as exc:  # noqa: BLE001 — нужен отчёт, а не падение
        return f"ошибка импорта: {exc}"
    try:
        return importlib.metadata.version(info.dist_name)   # запасной путь
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> int:
    """Печатает сведения о среде и возвращает код успеха."""
    print("=" * 68)
    print("ПРОВЕРКА ОКРУЖЕНИЯ: лабораторная работа №19, обработка звука")
    print("=" * 68)
    print(f"Python:      {platform.python_version()} ({platform.system()})")
    print(f"Исполняемый: {sys.executable}")
    print(f"Виртуальное окружение: {sys.prefix != sys.base_prefix}")

    ok_required = True
    print("\nБиблиотеки:")
    for info in PACKAGES:
        version = package_version(info)
        if version is None:
            status = "ОТСУТСТВУЕТ"
            if info.required:
                ok_required = False
        elif version.startswith("ошибка импорта"):
            status = version
            if info.required:
                ok_required = False
        else:
            status = version
        mark = "обязательно" if info.required else "дополнительно"
        print(f"  {info.dist_name:<14} {status:<28} [{mark}] {info.purpose}")

    ffmpeg = shutil.which("ffmpeg")
    print(f"\nffmpeg: {'найден: ' + ffmpeg if ffmpeg else 'не найден (не обязателен)'}")

    # Проверка звукового устройства не должна ронять скрипт в headless-среде.
    try:
        import sounddevice as sd  # noqa: F401
        devices = sd.query_devices()
        print(f"Аудиоустройства: доступно {len(devices)} записей")
    except Exception as exc:  # noqa: BLE001
        print(f"Аудиоустройства: недоступны ({type(exc).__name__}: {exc})")

    print("\nИтог:", "ядро установлено" if ok_required else "НЕТ ОБЯЗАТЕЛЬНЫХ БИБЛИОТЕК")
    print("Для установки: python -m pip install -r requirements.txt")
    return 0 if ok_required else 1


if __name__ == "__main__":
    raise SystemExit(main())
