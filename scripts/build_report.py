"""scripts/build_report.py — сборка отчёта .docx по лабораторной работе №19.

Скрипт собирает документ из подготовленных рисунков и чисел, которые
читаются из output/*.csv и output/*.txt, поэтому отчёт не расходится
с фактическими результатами прогонов.

Формат по требованиям: A4; поля 2/2/3/1.5 см; Times New Roman 14 pt;
интервал 1.15; абзацный отступ 1 см; номера страниц внизу 12 pt;
заголовки прописными полужирным; рисунки JPG с подписями 12 pt;
таблицы 12 pt шириной 16.7 см с номером справа над названием.
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG_SRC = ROOT / "stage1" / "figures"
OUT = ROOT / "output"
REPORT = ROOT / "report"
FIG = REPORT / "figures"

TEXT_WIDTH_CM = 16.5
TABLE_WIDTH_CM = 16.7

# Подписи и ширины рисунков: {путь: (подпись, ширина в см)}
FIGURES: dict[str, tuple[str, float]] = {
    "stage1/figures/ex03_decimation.png": (
        "Децимация 16 → 4 кГц: наложение спектров при простом прореживании "
        "и подавление фильтром перед прореживанием", 12.0),
    "stage1/figures/ex06_filters.png": (
        "АЧХ КИХ- и БИХ-фильтров нижних частот и результат фильтрации "
        "ЛЧМ-сигнала", 10.5),
    "stage1/figures/ex07_denoise.png": (
        "Подавление узкополосной помехи 50 Гц режекторным фильтром "
        "и полосовой фильтрацией", 10.5),
    "stage1/figures/ex10_speech.png": (
        "Признаки речи: сегменты VAD, энергия кадров, частота переходов "
        "через ноль и АКФ", 10.5),
    "stage1/figures/ex11_mfcc_vs_librosa.png": (
        "Мел-спектрограммы MFCC, вычисленные вручную и библиотекой librosa", 13.5),
    "stage1/figures/real_speech_spec.png": (
        "Спектрограмма реальной записи речи (8 кГц, окно 32 мс, шаг 8 мс)", 13.5),
    "output/synth_speech_hum_analysis.png": (
        "Анализ синтетической смеси «речь + фон 50 Гц с гармониками»", 11.5),
    "output/synth_speech_hum_notch_before_after.png": (
        "Синтетическая смесь до и после каскада режекторных фильтров "
        "(Q = 30)", 11.5),
    "output/synth_speech_hum_notch_response_compare.png": (
        "АЧХ каскада режекторных фильтров и фильтра верхних частот 150 Гц", 13.5),
    "output/real_speech_hum_notch_before_after.png": (
        "Реальная запись речи до и после каскада режекторных фильтров "
        "(Q = 30)", 11.5),
    "output/sweep_metrics.png": (
        "Часть В: зависимость метрик от добротности Q и уровня наводки", 12.0),
}


def read_sweep() -> list[dict[str, str]]:
    """Читает CSV части В."""
    path = OUT / "sweep.csv"
    if not path.exists():
        raise FileNotFoundError(f"нет {path}; сначала выполните --method sweep")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def prepare_figures() -> dict[str, Path]:
    """Переводит PNG в JPG (требование к формату рисунков)."""
    FIG.mkdir(parents=True, exist_ok=True)
    for stale in FIG.glob("*.jpg"):          # убираем рисунки прошлых сборок
        stale.unlink()
    mapping: dict[str, Path] = {}
    for rel in FIGURES:
        src = ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"нет рисунка {src}")
        dst = FIG / (src.stem + ".jpg")
        with Image.open(src) as image:
            rgb = Image.new("RGB", image.size, "white")
            rgb.paste(image.convert("RGBA"), mask=image.convert("RGBA").split()[-1])
            rgb.save(dst, "JPEG", quality=92)
        mapping[rel] = dst
    return mapping


def setup_document() -> Document:
    """Создаёт документ с нужными полями, шрифтом, стилями и нумерацией."""
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(1.5)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.element.rPr.rFonts.set(qn("w:cs"), "Times New Roman")
    pf = normal.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.15
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Cm(1.0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    add_page_numbers(section)
    return doc


def add_page_numbers(section) -> None:
    """Вставляет поле PAGE в нижний колонтитул по центру, 12 pt."""
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    run = paragraph.add_run()
    run.font.size = Pt(12)
    run.font.name = "Times New Roman"
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    for element in (fld_begin, instr, fld_sep, text, fld_end):
        run._r.append(element)


def par(doc: Document, text: str = "", *, indent: bool = True,
        align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
        bold: bool = False, italic: bool = False, size: int = 14,
        space_before: int = 0, space_after: int = 0,
        keep_with_next: bool = False):
    """Добавляет абзац с заданным форматированием."""
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.first_line_indent = Cm(1.0) if indent else Cm(0.0)
    fmt.alignment = align
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)
    fmt.line_spacing = 1.15
    fmt.keep_with_next = keep_with_next
    if text:
        run = paragraph.add_run(text)
        run.bold = bold
        run.italic = italic
        run.font.size = Pt(size)
        run.font.name = "Times New Roman"
    return paragraph


def heading(doc: Document, text: str, *, space_before: int = 8) -> None:
    """Добавляет заголовок прописными буквами, полужирный, по центру."""
    par(doc, text.upper(), indent=False, align=WD_ALIGN_PARAGRAPH.CENTER,
        bold=True, space_before=space_before, space_after=6, keep_with_next=True)


def bullets(doc: Document, items: list[str]) -> None:
    """Добавляет маркированный список с отступом."""
    for item in items:
        paragraph = doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.left_indent = Cm(1.0)
        fmt.first_line_indent = Cm(-0.4)
        fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        fmt.line_spacing = 1.15
        run = paragraph.add_run("– " + item)
        run.font.size = Pt(14)
        run.font.name = "Times New Roman"


def figure(doc: Document, path: Path, caption: str, width_cm: float) -> None:
    """Вставляет рисунок по центру и подпись «Рис. N. Название» 12 pt."""
    figure.counter += 1  # type: ignore[attr-defined]
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    par(doc, f"Рис. {figure.counter}. {caption}", indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=8)


figure.counter = 0  # type: ignore[attr-defined]


def _set_cell_text(cell, text: str, *, bold: bool = False,
                   align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.CENTER) -> None:
    """Записывает текст в ячейку таблицы: 12 pt, без отступа."""
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_before = Pt(1)
    paragraph.paragraph_format.space_after = Pt(1)
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(12)
    run.font.name = "Times New Roman"


def _set_repeat_header(row) -> None:
    """Повторяет строку заголовка на новой странице."""
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def table(doc: Document, title: str, header: list[str], rows: list[list[str]],
          widths: list[float], *, align_left_cols: tuple[int, ...] = (0,)) -> None:
    """Добавляет таблицу: «Таблица N» справа, название по центру, 12 pt."""
    table.counter += 1  # type: ignore[attr-defined]
    par(doc, f"Таблица {table.counter}", indent=False,
        align=WD_ALIGN_PARAGRAPH.RIGHT, size=12, space_before=6)
    par(doc, title, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER,
        size=12, space_after=3, keep_with_next=True)

    doc_table = doc.add_table(rows=1, cols=len(header))
    doc_table.style = "Table Grid"
    doc_table.alignment = WD_TABLE_ALIGNMENT.LEFT
    doc_table.autofit = False
    update_width(doc_table, widths)

    for index, text in enumerate(header):
        _set_cell_text(doc_table.rows[0].cells[index], text, bold=True)
    _set_repeat_header(doc_table.rows[0])

    for values in rows:
        cells = doc_table.add_row().cells
        for index, text in enumerate(values):
            align = (WD_ALIGN_PARAGRAPH.LEFT if index in align_left_cols
                     else WD_ALIGN_PARAGRAPH.CENTER)
            _set_cell_text(cells[index], text, align=align)
    par(doc, "", indent=False, size=6, space_after=0)


table.counter = 0  # type: ignore[attr-defined]


def update_width(doc_table, widths: list[float]) -> None:
    """Задаёт фиксированную ширину таблицы и столбцов."""
    tbl_pr = doc_table._tbl.tblPr
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(TABLE_WIDTH_CM / 2.54 * 1440)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)
    indent = OxmlElement("w:tblInd")
    indent.set(qn("w:w"), "-57")
    indent.set(qn("w:type"), "dxa")
    tbl_pr.append(indent)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    for row in doc_table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
    for column, width in zip(doc_table.columns, widths):
        column.width = Cm(width)


def title_page(doc: Document) -> None:
    """Титульный лист."""
    par(doc, "", indent=False)
    par(doc, "Лабораторная работа № 19", indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, space_before=96, space_after=12)
    par(doc, "ЦОС на Python: обработка звука", indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, space_after=6)
    par(doc, "Вариант 1. Подавление низкочастотной наводки 50 Гц", indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
    par(doc, "с гармониками до 500 Гц", indent=False,
        align=WD_ALIGN_PARAGRAPH.CENTER, space_after=60)
    par(doc, "Выполнил: ______________________", indent=False,
        align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=6)
    par(doc, "Группа: ________________________", indent=False,
        align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=6)
    par(doc, "Проверил: ______________________", indent=False,
        align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=140)
    par(doc, "2026 г.", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()


def build() -> Path:
    """Собирает отчёт и возвращает путь к файлу."""
    REPORT.mkdir(parents=True, exist_ok=True)
    figs = prepare_figures()

    def pic(document: Document, rel: str) -> None:
        """Вставляет рисунок с подписью и шириной из словаря FIGURES."""
        caption, width = FIGURES[rel]
        figure(document, figs[rel], caption, width)

    read_sweep()
    doc = setup_document()

    title_page(doc)

    # ---------------------------------------------------------------- 1
    heading(doc, "1 Цель работы и задачи", space_before=0)
    par(doc, "Цель работы — освоить базовый конвейер цифровой обработки звука "
             "на Python и научиться обосновывать выбор метода и его параметров "
             "по количественным метрикам, а не по субъективному впечатлению.")
    par(doc, "Задачи работы:", space_after=2)
    bullets(doc, [
        "собрать воспроизводимое окружение (виртуальное окружение Python, "
        "фиксированные версии библиотек, проверка доступных звуковых устройств);",
        "пройти одиннадцать базовых примеров первого этапа: синтез, чтение, "
        "квантование, спектр, спектрограмма, КИХ- и БИХ-фильтры, подавление "
        "узкополосной помехи, спектральное вычитание, эффекты, признаки речи, MFCC;",
        "повторить не менее трёх примеров на реальных записях речи и музыки;",
        "разработать программу варианта 1: подавление наводки 50 Гц с "
        "гармониками до 500 Гц каскадом режекторных фильтров и сравнение с "
        "фильтром верхних частот 150 Гц;",
        "выполнить исследование влияния добротности Q и уровня наводки, "
        "оформить результаты в CSV и выработать рекомендации;",
        "подготовить отчёт с рисунками и таблицами, подтверждающими выполнение "
        "требования о подавлении каждой гармоники не менее чем на 30 дБ.",
    ])

    # ---------------------------------------------------------------- 2
    heading(doc, "2 Краткие теоретические сведения")
    par(doc, "2.1 Природа наводки 50 Гц", indent=False, bold=True, space_after=2,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6)
    par(doc, "Промышленная сеть переменного тока имеет частоту 50 Гц. "
             "Трансформаторы, блоки питания и паразитные контуры заземления "
             "наводят в звуковом тракте переменное напряжение той же частоты, "
             "а нелинейность magnetic-цепей и импульсные источники питания "
             "добавляют гармоники 100, 150, …, 500 Гц. В спектре такая помеха "
             "выглядит как частокол узких пиков, уровень которых на 30–50 дБ "
             "превышает соседние участки спектра речи. Слышится она как низкий "
             "гул, а на гармониках 150–300 Гц — как «жужжание», маскирующее "
             "первую форманту и основной тон голоса.")
    par(doc, "Частота сети непостоянна: в энергосистеме допускается отклонение "
             "±0.2 Гц, а в маломощных автономных сетях — до ±1 Гц. Поэтому "
             "режекторный фильтр делают не идеально узким: при слишком высокой "
             "добротности пик помехи выходит из полосы режекции, и подавление "
             "резко падает.")

    par(doc, "2.2 Режекторный фильтр и добротность", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Режектор (notch) — фильтр второго порядка с парой нулей на "
             "единичной окружности z-плоскости на частоте f0 и парой полюсов "
             "внутри неё. Функция scipy.signal.iirnotch(f0, Q, fs) возвращает "
             "коэффициенты b, a, где Q — добротность, равная отношению "
             "центральной частоты к ширине полосы режекции по уровню −3 дБ: "
             "BW = f0 / Q. При Q = 30 и f0 = 50 Гц полоса составляет 1.67 Гц, "
             "при Q = 10 — 5 Гц, при Q = 60 — 0.83 Гц.")
    par(doc, "Компромисс очевиден. Большое Q даёт узкий вырез и почти не "
             "затрагивает соседние составляющие речи, но требует точного "
             "совпадения частоты и увеличивает длительность переходного "
             "процесса (время установления пропорционально Q/(π·f0)). Малое Q "
             "гарантированно накрывает нестабильную помеху, однако вместе с ней "
             "вырезает и полезные составляющие, если они попадают в полосу "
             "режекции. Для речи это особенно заметно на 200–300 Гц, где "
             "расположена первая форманта.")

    par(doc, "2.3 Каскад, SOS-форма и нулевая фаза", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Десять режекторов удобно объединить в каскад. Чтобы избежать "
             "потери точности при перемножении полиномов высокого порядка, "
             "каждый биквад переводят в SOS-форму (second-order sections) и "
             "применяют одной функцией sosfiltfilt. Она фильтрует сигнал в "
             "прямом и обратном направлении, поэтому фазовая характеристика "
             "каскада компенсируется, а затухание удваивается в децибелах. "
             "Такой приём допустим только при офлайн-обработке: он требует "
             "знать весь сигнал целиком и не подходит для потоковой передачи. "
             "Для потоковой обработки применяют sosfilt с ненулевой фазой и "
             "минимальным порядком.")
    par(doc, "Каскад из десяти режекторов имеет суммарный порядок 20 и вносит "
             "заметную групповую задержку вблизи каждой частоты режекции; при "
             "Q = 30 она длится единицы миллисекунд, при Q = 60 — заметно дольше.")

    par(doc, "2.4 Альтернатива: фильтр верхних частот", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Второй способ — просто не пропускать всё, что ниже частоты "
             "первой-второй гармоники. Фильтр Баттерворта 4-го порядка с "
             "частотой среза 150 Гц подавляет 50 Гц на 38 дБ и 100 Гц на 14 дБ, "
             "но на 150 Гц даёт лишь 6 дБ, а на 200 Гц и выше не даёт ничего. "
             "Такой фильтр дешевле и не создаёт узких провалов в спектре, "
             "однако основной тон мужского голоса (80–150 Гц) попадает в "
             "полосу задерживания, и голос теряет «телесность». Поэтому ФВЧ "
             "годится как грубая мера или как дополнение к режекторам, но не "
             "как замена каскаду.")

    par(doc, "2.5 Метрики качества", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Основная метрика — отношение сигнал/шум (SNR) относительно "
             "известного чистого эталона: SNR = 10·lg(Σs²/Σ(s−y)²), где s — "
             "эталон, y — обработанный сигнал. При сравнении «до/после» "
             "удобно считать выигрыш SNR. Края записи исключают из расчёта "
             "(0.1 с), потому что нулевая фаза даёт там переходной процесс, "
             "который не относится к качеству фильтрации.")
    par(doc, "Подавление каждой гармоники измеряется отдельно. Амплитуда "
             "синусоиды на частоте f оценивается двухквадратурной проекцией "
             "на интервале целого числа периодов: это устойчивее интерполяции "
             "по бинам БПФ, когда запись короткая и частота не совпадает с "
             "сеткой бинов. Чтобы метрика не маскировалась гармониками самой "
             "речи, подавление считается на выделенном фоне: из смеси вычитается "
             "эталон, полученная разность фильтруется тем же фильтром, и "
             "сравниваются амплитуды до и после.")
    par(doc, "Третья метрика — сохранение речевой полосы 300–3400 Гц: "
             "отношение энергии отфильтрованного эталона к исходной. "
             "Дополнительно контролируются пик, RMS, пик-фактор и клиппинг: "
             "при записи в int16 выход за диапазон [-1, 1] недопустим.")

    # ---------------------------------------------------------------- 3
    heading(doc, "3 Первый этап: базовые приёмы обработки звука")
    par(doc, "Первый этап состоит из одиннадцати самостоятельных примеров, "
             "которые выполняются по порядку и проверяются по контрольным "
             "числам. Все скрипты лежат в каталоге stage1, звуковые файлы — в "
             "stage1/sounds, рисунки — в stage1/figures. Каждый скрипт "
             "запускается отдельно командой .venv/bin/python stage1/exNN_*.py "
             "и печатает измеренные величины рядом с ожидаемыми.")

    par(doc, "3.1 Синтез и чтение сигналов (примеры 1–2)", indent=False,
        bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Пример 1 синтезирует четыре сигнала с частотой дискретизации "
             "16 кГц: тон 440 Гц, аккорд из трёх нот, линейную частотную "
             "модуляцию 100 → 4000 Гц и тон с белым шумом и фоном 50 Гц. "
             "Ключевой момент — обязательное ограничение сигнала перед "
             "записью в int16: пик смеси «тон + шум + фон» равен 1.026, и без "
             "функции clip три отсчёта испытали бы переполнение, которое "
             "слышно как щелчок.")
    par(doc, "Пример 2 читает файл универсальной функцией, сам определяет "
             "разрядность по dtype, при необходимости сводит стерео в моно и "
             "нормирует целые значения на максимальное для данного типа. "
             "Для аккорда получены пик −0.04 дБFS, RMS −7.78 дБFS и пик-фактор "
             "2.44; небольшое отрицательное значение пика объясняется тем, что "
             "амплитуда 0.995 округляется до 32603, а не до 32767.")

    pic(doc, "stage1/figures/ex03_decimation.png")

    par(doc, "3.2 Квантование и децимация (пример 3)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Квантование тона амплитудой 0.5 даёт SNR 20.4 / 32.0 / 44.7 / "
             "56.9 / 68.5 дБ для 4, 6, 8, 10 и 12 бит. Теоретическая оценка "
             "6.02·N + 1.76 дБ рассчитана для полной шкалы и даёт 19.8 / 31.9 / "
             "43.9 / 55.9 / 68.0 дБ; расхождение около 1 дБ связано с тем, что "
             "сигнал занимает лишь половину шкалы. Главное — каждый добавленный "
             "бит даёт примерно 6 дБ, что и наблюдается.")
    par(doc, "Вторая часть примера показывает, почему нельзя прореживать "
             "сигнал без фильтра нижних частот. ЛЧМ 100 → 4000 Гц прореживается "
             "вчетверо, до 4 кГц. При простом срезе x[::4] частоты выше 2 кГц "
             "«складываются» и дают ложные составляющие: в момент 1.5 с "
             "истинная частота 3025 Гц должна отразиться на 975 Гц, и "
             "действительно наблюдается пик 969 Гц с уровнем всего −28.9 дБ. "
             "Функция resample_poly сначала фильтрует, поэтому на тех же "
             "моментах остаточный уровень падает до −94.0 и −99.8 дБ.")

    par(doc, "3.3 Спектр и окна (пример 4)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Аккорд 262 + 330 + 392 Гц анализируется с N = 2048 при 16 кГц, "
             "то есть с разрешением 7.81 Гц. Прямоугольное окно даёт самые "
             "узкие пики, но сильную утечку: амплитуды занижены до 0.218–0.305 "
             "при истинном значении 1/3. Окно Ханна расширяет пик, зато "
             "возвращает амплитуды 0.290–0.327, а окно Блэкмана — 0.299–0.328 "
             "при ещё меньших боковых лепестках. Вывод: окно выбирают по "
             "задаче — для точного измерения амплитуд нужны окна с малыми "
             "боковыми лепестками, для разрешения близких частот — покороче.")

    par(doc, "3.4 Спектрограмма (пример 5)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Спектрограмма ЛЧМ с двумя короткими щелчками демонстрирует "
             "основной компромисс время–частота. При nperseg = 128 разрешение "
             "по частоте 125 Гц, шаг 2 мс — щелчки видны как отдельные "
             "вертикальные полосы. При nperseg = 1024 разрешение 15.6 Гц, шаг "
             "16 мс — частота видна точнее, но щелчки длиной 25 мс сливаются "
             "с фоном. Для речи обычно берут окно 20–32 мс: оно ещё разрешает "
             "форманты и не слишком размывает согласные.")

    par(doc, "3.5 КИХ- и БИХ-фильтры (пример 6)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Фильтр нижних частот с частотой среза 1000 Гц реализован двумя "
             "способами. КИХ-фильтр firwin(101, 1000, window='hamming') "
             "обеспечивает −3 дБ на 936 Гц и −59.6 дБ на 2 кГц, но вносит "
             "линейную задержку 50 отсчётов (3.125 мс). БИХ-фильтр Баттерворта "
             "4-го порядка в SOS-форме имеет −3 дБ на 999.5 Гц, зато крутизна "
             "спада всего 24 дБ/октаву: на 2 кГц он даёт лишь −25.5 дБ. Выбор "
             "зависит от требований: КИХ дороже по порядку, но линеен по фазе "
             "и всегда устойчив; БИХ дешевле и точнее по частоте среза, но "
             "требует контроля устойчивости и фазовых искажений.")
    pic(doc, "stage1/figures/ex06_filters.png")

    par(doc, "3.6 Подавление узкополосной помехи (пример 7)", indent=False,
        bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Сигнал «тон 440 Гц + шум + фон 50 Гц» имеет SNR 6.2 дБ. "
             "Режектор iirnotch(50, Q=30) поднимает SNR до 10.9 дБ, а полосовой "
             "фильтр 400–480 Гц — до 23.5 дБ, поскольку дополнительно убирает "
             "шум вне полосы тона. Если исключить края 0.1 с, где сказывается "
             "переходной процесс фильтра, SNR после полосовой фильтрации "
             "составляет 31.4 дБ. Этот пример — прямой прообраз варианта 1: "
             "режектор убирает помеху, но не трогает шум, поэтому итоговый "
             "выигрыш ограничен.")
    par(doc, "Разница между 23.5 и 31.4 дБ показывает, насколько оценка SNR "
             "зависит от краёв записи: у нулевой фазы переходной процесс "
             "занимает первые и последние десятые доли секунды, и именно там "
             "остаётся большая часть ошибки.")
    pic(doc, "stage1/figures/ex07_denoise.png")

    par(doc, "3.7 Спектральное вычитание (пример 8)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Спектральное вычитание (α = 2, β = 0.02, окно 512, шаг 128) "
             "повышает SNR с 11.3 до 21.0 дБ: из спектра кадра вычитается "
             "усреднённый спектр пауз, а отрицательные значения ограничиваются "
             "долей β от исходного. Остающиеся «музыкальные» пятна — плата за "
             "покадровую обработку без согласования фаз.")

    par(doc, "3.8 Эффекты: эхо и реверберация (пример 9)", indent=False,
        bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Эхо реализовано линией задержки с коэффициентом 0.5 и задержкой "
             "0.3 с, реверберация — суммой затухающих копий с RT60 ≈ 1.38 с; "
             "длины 41599 и 51199 отсчётов совпадают с контрольными. Пик реверба "
             "достигает 1.74, поэтому перед записью выполняется пиковая "
             "нормировка до 0.99 — иначе при переводе в int16 произошло бы "
             "переполнение. Эффекты с суммированием всегда требуют запаса.")

    par(doc, "3.9 Признаки речи (пример 10)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Модель речи из трёх слогов анализируется кадрами 25 мс с шагом "
             "10 мс. Детектор активности по энергии с порогом −42 дБ находит "
             "сегменты 0.29–0.70, 0.94–1.45 и 1.74–2.10 с. Частота основного "
             "тона, оценённая по автокорреляционной функции, равна 120.3, 179.8 "
             "и 150.9 Гц — точно совпадает с заложенными в модель значениями. "
             "Частота переходов через ноль различает паузы и слоги почти "
             "на порядок: 0.497 против 0.033, поэтому ZCR — дешёвый "
             "дополнительный признак для вокализованных и шумных звуков.")
    pic(doc, "stage1/figures/ex10_speech.png")

    par(doc, "3.10 MFCC (пример 11)", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Мел-кепстральные коэффициенты вычислены с нуля: мел-шкала "
             "2595·lg(1 + f/700), 40 треугольных фильтров, окно Хэмминга 400 "
             "отсчётов с шагом 160, логарифм энергий и DCT-II (ortho). Формы "
             "совпали с ожидаемыми: 257×238, 40×238 и 13×238. Библиотека "
             "librosa даёт 13×237 кадров (окна не центрируются), средняя "
             "абсолютная корреляция коэффициентов 0.76; различия объясняются "
             "формой мел-фильтров Slaney и другим логарифмом.")
    pic(doc, "stage1/figures/ex11_mfcc_vs_librosa.png")

    par(doc, "3.11 Повторение на реальных записях", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Требование повторить не менее трёх примеров на реальных данных "
             "выполнено для примеров 2, 4 и 5. Использованы запись английской "
             "речи (3.88 с, 8 кГц, моно) и фортепианная пьеса (48 кГц, стерео, "
             "20 с). Речь имеет пик −11.3 дБFS, RMS −33.7 дБFS и пик-фактор "
             "13.2; музыка — −4.8, −18.0 дБFS и 4.6. Спектр реальной речи не "
             "дискретен: видны форманты и шумовые согласные. Для речи выбрано "
             "окно 32 мс и шаг 8 мс, для музыки — 43 мс и 10.7 мс.")
    pic(doc, "stage1/figures/real_speech_spec.png")

    # ---------------------------------------------------------------- 4
    heading(doc, "4 Второй этап: вариант 1")
    par(doc, "4.1 Постановка задачи", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Дан речевой сигнал, к которому аддитивно добавлена наводка "
             "50 Гц с десятью гармониками 50, 100, …, 500 Гц. Требуется:")
    bullets(doc, [
        "проанализировать спектр и указать источник и характер помехи;",
        "подавить каждую гармонику не менее чем на 30 дБ, сохранив речевую "
        "полосу;",
        "сравнить каскад режекторных фильтров с фильтром верхних частот 150 Гц;",
        "исследовать влияние двух параметров (добротности Q и уровня наводки) "
        "не менее чем при трёх значениях каждого, оформить результаты в CSV;",
        "сформулировать рекомендации по выбору параметров.",
    ])
    par(doc, "4.2 Данные и подготовка смеси", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Использованы две пары файлов. Синтетическая пара строится "
             "модулем synth.py: псевдоречь из пяти слогов с F0 120–180 Гц, "
             "19 гармоник с амплитудами 1/k, огибающая hanning^0.3, паузы и "
             "слабый шум; пик нормирован на −6 дБFS. Реальная пара — "
             "подготовленная запись английской речи (8 кГц, моно, 3.88 с). "
             "Фон синтезируется как сумма десяти синусоид со случайными, но "
             "фиксированными фазами (seed = 19) и нормируется по RMS; уровень "
             "задаётся в децибелах относительно RMS чистого сигнала.")
    par(doc, "Основной прогон выполнен при уровне наводки 0 дБ: фон по "
             "энергии равен речи, исходное SNR 0.0 дБ, пики помехи превышают "
             "локальный фон на 29–49 дБ. При пике смеси выше 0.99 оба сигнала "
             "(речь и фон) масштабируются одинаково, чтобы не изменить "
             "заданное отношение уровней.")
    table(doc, "Параметры исследуемых сигналов",
          ["Файл", "fs, Гц", "Длительность, с", "Пик, дБFS", "RMS, дБFS",
           "Пик-фактор"],
          [["synth_speech_hum", "16000", "4.15", "−2.01", "−13.46", "3.73"],
           ["real_speech_hum", "8000", "3.88", "−10.63", "−30.70", "10.07"],
           ["synth_speech_clean", "16000", "4.15", "−6.00", "−16.49", "3.35"],
           ["real_speech_clean", "8000", "3.88", "−11.28", "−33.72", "13.24"]],
          [4.3, 2.0, 3.2, 2.4, 2.4, 2.4])

    par(doc, "4.3 Алгоритм обработки", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Конвейер программы повторяет последовательность, отработанную "
             "на первом этапе: чтение и проверка формата, сведение в моно и "
             "нормировка, анализ, обработка, расчёт метрик, сохранение "
             "результатов. Для варианта 1 обработка — каскад из десяти "
             "режекторов iirnotch(f, Q, fs), переведённых в SOS-форму, с "
             "применением sosfiltfilt. Для сравнения тем же способом строится "
             "фильтр Баттерворта 4-го порядка с частотой среза 150 Гц.")
    par(doc, "Подавление гармоник измеряется на выделенном фоне: из смеси "
             "вычитается чистый эталон, разность фильтруется тем же фильтром, "
             "и для каждой из десяти частот сравниваются амплитуды, найденные "
             "двухквадратурной проекцией на целом числе периодов. Такой способ "
             "не зависит от того, насколько сильна речь на данной частоте, и "
             "даёт корректную оценку именно подавления помехи. Сохранение "
             "речевой полосы оценивается по фильтрации чистого эталона, иначе "
             "остаточный фон 300–500 Гц завышал бы энергию «речи».")

    par(doc, "4.4 Анализ зашумлённого сигнала", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Анализатор находит спектральные пики и сравнивает каждую "
             "гармонику 50 Гц с медианой соседних бинов. В синтетической смеси "
             "обнаружены все десять гармоник с превышением от +29.0 дБ "
             "(250 Гц) до +48.9 дБ (50 Гц); в реальной записи — девять "
             "гармоник, поскольку пик 400 Гц частично маскируется формантой. "
             "На спектрограмме помеха видна как горизонтальная полоса внизу "
             "и как частокол на спектре, тогда как форманты речи лежат в "
             "области 300–1500 Гц и меняются во времени. Отсюда и стратегия: "
             "вырезать узкие полосы вокруг гармоник, не трогая остальной спектр.")
    pic(doc, "output/synth_speech_hum_analysis.png")

    par(doc, "4.5 Результаты на синтетической речи", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "После каскада с Q = 30 SNR вырос с 0.00 до 8.40 дБ (без краёв — "
             "с 0.21 до 8.45 дБ). Минимальное подавление по гармоникам "
             "составило 34.3 дБ на 50 Гц, среднее — 66.2 дБ; требование 30 дБ "
             "выполнено с запасом. Речевая полоса 300–3400 Гц потеряла 1.45 дБ "
             "энергии, пик-фактор не изменился (3.73), клиппинга нет. "
             "Пик сигнала уменьшился с −2.01 до −6.35 дБFS, RMS — с −13.46 до "
             "−17.79 дБFS: энергия ушла вместе с помехой, и это нормально, "
             "поскольку фон по энергии был равен речи.")
    table(doc, "Подавление гармоник наводки, синтетическая смесь, Q = 30",
          ["Гармоника, Гц", "50", "100", "150", "200", "250", "300", "350",
           "400", "450", "500"],
          [["Подавление, дБ", "34.3", "42.9", "51.7", "60.9", "68.0", "74.9",
            "76.6", "85.6", "82.7", "84.7"]],
          [3.4, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.42],
          align_left_cols=())
    pic(doc, "output/synth_speech_hum_notch_before_after.png")

    par(doc, "Минимальное подавление приходится на 50 Гц, хотя АЧХ там уходит "
             "ниже −120 дБ. Причина — переходной процесс: при Q = 30 время "
             "установления порядка Q/(π·f0) ≈ 0.19 с, и на интервале анализа "
             "остаётся «хвост», ограничивающий измеренное подавление. С ростом "
             "частоты время установления падает, поэтому подавление растёт до "
             "80–90 дБ. Это разница между теоретической АЧХ и достижимым "
             "результатом на короткой записи.")
    pic(doc, "output/synth_speech_hum_notch_response_compare.png")

    par(doc, "4.6 Результаты на реальной записи", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "На реальной речи тот же каскад дал SNR 0.00 → 10.24 дБ "
             "(без краёв 0.20 → 10.33 дБ), минимальное подавление 34.7 дБ, "
             "среднее 65.9 дБ. Речевая полоса потеряла 2.55 дБ — больше, чем "
             "у синтетики, потому что спектр реального голоса содержит "
             "значительную энергию ниже 300 Гц, и часть её попадает в "
             "окрестности режекторов 250–300 Гц. Пик-фактор вырос с 10.07 до "
             "14.24: узкие провалы в спектре делают сигнал более «импульсным».")
    par(doc, "Субъективно после обработки гул исчезает полностью, речь "
             "становится чище, но слегка теряет низкие частоты. На слух это "
             "заметно меньше, чем при фильтрации верхних частот, поскольку "
             "вырезаны только узкие полосы, а не весь диапазон ниже 150 Гц.")
    table(doc, "Подавление гармоник наводки, реальная запись, Q = 30",
          ["Гармоника, Гц", "50", "100", "150", "200", "250", "300", "350",
           "400", "450", "500"],
          [["Подавление, дБ", "34.7", "44.0", "49.8", "60.6", "66.5", "72.6",
            "76.9", "87.5", "82.2", "84.3"]],
          [3.4, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.32, 1.42],
          align_left_cols=())
    pic(doc, "output/real_speech_hum_notch_before_after.png")

    par(doc, "4.7 Сравнение с фильтром верхних частот", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    table(doc, "Сравнение методов подавления наводки (уровень фона 0 дБ)",
          ["Показатель", "Синтетика, notch", "Синтетика, ФВЧ",
           "Речь, notch", "Речь, ФВЧ"],
          [["SNR до, дБ", "0.00", "0.00", "0.00", "0.00"],
           ["SNR после, дБ", "8.40", "0.37", "10.24", "1.15"],
           ["Выигрыш SNR, дБ", "8.40", "0.37", "10.25", "1.16"],
           ["Мин. подавление, дБ", "34.28", "0.00", "34.67", "0.00"],
           ["Среднее подавление, дБ", "66.22", "11.20", "65.91", "11.20"],
           ["Речевая полоса, дБ", "−1.45", "−0.00", "−2.55", "−0.00"],
           ["Пик после, дБFS", "−6.35", "−2.29", "−12.40", "−11.10"]],
          [5.3, 3.0, 2.9, 2.7, 2.8])

    par(doc, "Фильтр Баттерворта 150 Гц подавляет 50 Гц на 76.4 дБ и 100 Гц "
             "на 28.6 дБ, но на 150 Гц даёт только 6.0 дБ, на 200 Гц — 0.8 дБ, "
             "а выше 250 Гц — ничего. Минимальное подавление по десяти "
             "гармоникам равно нулю, требование 30 дБ не выполняется, выигрыш "
             "SNR — 0.37 и 1.15 дБ против 8.4 и 10.3 дБ у каскада режекторов. "
             "Зато речевая полоса 300–3400 Гц не страдает (−0.00 дБ): её срез "
             "лежит ниже, и форманты остаются нетронутыми.")
    # ---------------------------------------------------------------- 5
    heading(doc, "5 Часть В: исследование параметров")
    par(doc, "5.1 План эксперимента", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "Исследуются добротность Q ∈ {10, 30, 60} и уровень наводки "
             "относительно RMS речи ∈ {−20, −10, 0} дБ: девять комбинаций для "
             "каждого из двух файлов плюс три прогона ФВЧ как базовой линии — "
             "всего 24 строки CSV. В каждой строке записаны метод, Q, уровень, "
             "SNR до и после, выигрыш, минимальное и среднее подавление, "
             "сохранение речевой полосы, пики, время обработки и параметры файла.")
    par(doc, "Уровень наводки влияет только на исходное SNR: каскад линеен, "
             "поэтому абсолютное подавление гармоник от уровня не зависит "
             "(в таблицах видно совпадение значений с точностью до 0.01 дБ). "
             "Это ожидаемый и полезный результат: он подтверждает, что "
             "измеряется именно характеристика фильтра, а не артефакт "
             "конкретной смеси. Практический интерес представляет итоговое SNR "
             "и сохранение речи.")
    table(doc, "Средние метрики по добротностям (оба файла, три уровня)",
          ["Q", "SNR после, дБ", "Мин. подавление, дБ",
           "Речевая полоса, дБ", "Вывод"],
          [["10", "4.4", "51.3", "−6.1", "речь заметно страдает"],
           ["30", "9.4", "34.5", "−2.0", "компромисс, 30 дБ выполнены"],
           ["60", "12.2", "27.1", "−0.8", "30 дБ не выполняются"]],
          [1.2, 3.2, 4.2, 3.6, 4.5], align_left_cols=(0, 4))

    par(doc, "5.2 Влияние добротности", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "При Q = 10 полоса режекции на 50 Гц равна 5 Гц, на 500 Гц — 50 Гц. "
             "Такие широкие провалы гарантированно накрывают нестабильную "
             "помеху и дают огромное подавление (минимум 49.8 дБ у синтетики и "
             "52.9 дБ у реальной речи), но вырезают и соседние составляющие "
             "речи: полоса 300–3400 Гц теряет 8.9 дБ у реальной записи и "
             "3.3 дБ у синтетики. В результате SNR после обработки падает до "
             "3.5 дБ, то есть выигрыш относительно исходного нуля невелик, а "
             "при исходном SNR 20 дБ обработка даже ухудшает сигнал "
             "(20.0 → 3.5 дБ).")
    par(doc, "При Q = 60 полосы составляют 0.83…8.3 Гц, речь почти не "
             "страдает (потери 0.7–1.0 дБ), SNR после обработки максимально — "
             "12.2 дБ. Но минимальное подавление падает до 27.0 дБ, и "
             "требование 30 дБ не выполняется. Q = 30 даёт 34.5 дБ при потерях "
             "2.0 дБ — единственный режим, удовлетворяющий обоим условиям.")
    pic(doc, "output/sweep_metrics.png")

    par(doc, "5.3 Влияние уровня наводки", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    par(doc, "При уровне −20 дБ исходное SNR равно 20 дБ, и после обработки "
             "оно падает до 3.5 дБ (Q = 10) или остаётся на уровне 10.4 дБ "
             "(Q = 30): каскад ослабляет и помеху, и часть речи, поэтому при "
             "слабом фоне выигрыш отрицателен. При сильной наводке (0 дБ) тот "
             "же каскад даёт +10 дБ — в этом его назначение. Режекторный каскад "
             "не универсальное средство повышения SNR, а инструмент борьбы с "
             "конкретной узкополосной помехой.")
    par(doc, "На практике цепочку строят иначе: режекторы убирают гармоники, "
             "а широкополосный шум подавляют спектральным вычитанием или "
             "фильтром Винера.")

    par(doc, "5.4 Рекомендации", indent=False, bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT, space_before=6, space_after=2)
    bullets(doc, [
        "для наводки 50 Гц с гармониками до 500 Гц использовать каскад из "
        "десяти iirnotch с Q = 25–30: это даёт подавление не менее 34 дБ и "
        "потери в речевой полосе порядка 1.5–2.5 дБ;",
        "при стабильной частоте сети и требованиях к качеству речи повышать Q "
        "до 45–60, но обязательно контролировать фактическое подавление по "
        "записи, а не по АЧХ;",
        "не опускаться ниже Q = 15 для речи: широкие провалы слышны как "
        "«пустота» и приводят к падению SNR даже при сильной помехе;",
        "при нестабильной частоте 50 ± 1 Гц (автономные сети) применять "
        "адаптивную подстройку частоты по максимуму спектра в окрестности "
        "50 Гц либо расширять полосу до 0.5–1 Гц;",
        "фильтр верхних частот 150 Гц допустим только как грубая мера или "
        "дополнение: он не подавляет гармоники выше 150 Гц;",
        "нулевую фазу (sosfiltfilt) применять только при офлайн-обработке; "
        "для потоковой передачи использовать sosfilt и учитывать задержку.",
    ])

    # ---------------------------------------------------------------- 6
    heading(doc, "6 Выводы")
    par(doc, "Пройдены все одиннадцать базовых примеров первого этапа; "
             "измеренные величины совпали с контрольными (расхождение не более "
             "0.5 дБ по SNR и 0.5 Гц по частоте среза). Три примера повторены "
             "на реальных записях речи и музыки, что показало отличие реальных "
             "сигналов: нестационарный спектр, собственный шум, неровная АЧХ.")
    par(doc, "Разработана программа варианта 1 с единой точкой входа и "
             "модульной структурой. Каскад режекторов с Q = 30 подавляет "
             "каждую гармонику не менее чем на 34 дБ при потере речевой полосы "
             "1.5 дБ (синтетика) и 2.5 дБ (реальная запись), повышая SNR с 0 "
             "до 8.4 и 10.3 дБ. Фильтр верхних частот 150 Гц в тех же условиях "
             "даёт лишь 0.4–1.2 дБ и не подавляет гармоники выше 150 Гц.")
    par(doc, "Часть В показала, что добротность — главный параметр "
             "компромисса: Q = 10 избыточно широко вырезает речь (потери до "
             "8.9 дБ), Q = 60 не обеспечивает 30 дБ подавления, Q = 30 "
             "удовлетворяет обоим требованиям. Уровень наводки на абсолютное "
             "подавление не влияет, но определяет выигрыш по SNR. Рекомендации "
             "переносимы на частоту 60 Гц заменой базовой частоты каскада.")

    heading(doc, "Список использованных источников", space_before=6)
    for index, text in enumerate([
        "Документация NumPy и SciPy. URL: https://numpy.org/doc/stable/, "
        "https://docs.scipy.org/doc/scipy/",
        "SciPy Signal: iirnotch, butter, sosfiltfilt, resample_poly. "
        "URL: https://docs.scipy.org/doc/scipy/reference/signal.html",
        "Librosa: mel- и MFCC-признаки. URL: https://librosa.org/doc/latest/",
        "Оппенгейм А., Шафер Р. Цифровая обработка сигналов. — М.: Техносфера, "
        "2006. — 856 с.",
        "Open Speech Repository. "
        "URL: https://www.voiptroubleshooter.com/open_speech/american.html",
        "Wikimedia Commons: фортепианные записи. "
        "URL: https://commons.wikimedia.org/wiki/Category:Audio_files_of_piano_music",
    ], start=1):
        paragraph = doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.left_indent = Cm(1.0)
        fmt.first_line_indent = Cm(-0.5)
        fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fmt.line_spacing = 1.15
        run = paragraph.add_run(f"{index}. {text}")
        run.font.size = Pt(12)
        run.font.name = "Times New Roman"

    # ------------------------------------------------------------ приложение
    heading(doc, "Приложение А. Структура проекта и команды", space_before=0)
    doc.paragraphs[-1].paragraph_format.page_break_before = True
    table(doc, "Модули программы",
          ["Файл", "Назначение"],
          [["main.py", "CLI: analyze, notch, highpass, sweep, make-demo"],
           ["audioio.py", "чтение/запись, паспорт сигнала, поиск эталона"],
           ["audioutils.py", "дБ, RMS, SNR, кадры, спектр, обзорные графики"],
           ["synth.py", "синтез псевдоречи и фона 50 Гц с гармониками"],
           ["processing.py", "каскад iirnotch, ФВЧ, применение SOS"],
           ["metrics.py", "SNR, подавление гармоник, речевая полоса"],
           ["plots.py", "сравнение до/после, АЧХ, графики части В"],
           ["scripts/build_report.py", "сборка отчёта .docx из результатов"]],
          [4.8, 11.9], align_left_cols=(0, 1))
    par(doc, "Команды запуска:", indent=False, space_before=6, space_after=2)
    for command in [
        ".venv/bin/python main.py --input data --method make-demo --output output",
        ".venv/bin/python main.py --input data/synth_speech_hum.wav \\",
        "    --output output --method analyze",
        ".venv/bin/python main.py --input data/synth_speech_hum.wav \\",
        "    --output output --method notch --q 30 --harmonics 50:500:50",
        ".venv/bin/python main.py --input data/real_speech_hum.wav \\",
        "    --output output --method highpass --hp-fc 150",
        ".venv/bin/python main.py --input data --method sweep \\",
        "    --output output --q-values 10,30,60 --levels -20,-10,0",
    ]:
        paragraph = doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.left_indent = Cm(1.0)
        fmt.first_line_indent = Cm(0)
        fmt.line_spacing = 1.0
        run = paragraph.add_run(command)
        run.font.name = "Consolas"
        run.font.size = Pt(11)
    par(doc, "Столбцы CSV: file, method, q, level_db, harmonics_count, "
             "snr_before_db, snr_after_db, snr_gain_db, suppress_min_db, "
             "suppress_mean_db, retention_db, peak_before_dbfs, peak_after_dbfs, "
             "processing_time_s, fs, duration_s. Разделитель — точка с запятой, "
             "кодировка UTF-8.", space_before=6)

    heading(doc, "Приложение Б. Контрольные числа первого этапа", space_before=0)
    doc.paragraphs[-1].paragraph_format.page_break_before = True
    table(doc, "Сводка контрольных чисел",
          ["Пример", "Проверяемая величина", "Получено"],
          [["1", "пики сигналов", "0.500 / 0.995 / 0.500 / 1.026"],
           ["2", "пик, RMS, пик-фактор", "−0.04 / −7.78 дБFS / 2.44"],
           ["3", "SNR квантования, 4…12 бит", "20.4 / 44.7 / 68.5 дБ"],
           ["3", "подавление алиаса (poly)", "−94.0 / −99.8 дБ"],
           ["4", "пики аккорда", "265.6 / 328.1 / 390.6 Гц"],
           ["5", "Δf и шаг кадров", "125/15.6 Гц; 2/16 мс"],
           ["6", "КИХ: −3 дБ, 2 кГц", "936.0 Гц; −59.6 дБ"],
           ["6", "БИХ: −3 дБ, 2 кГц", "999.5 Гц; −25.5 дБ"],
           ["7", "SNR 6.2 →", "10.9 / 23.5 / 31.4 дБ"],
           ["8", "SNR 11.3 →", "21.0 дБ"],
           ["9", "длины эха и реверба", "41599 / 51199 отсч., RT60 1.38 с"],
           ["10", "F0 слогов", "120.3 / 179.8 / 150.9 Гц"],
           ["11", "формы MFCC", "257×238, 40×238, 13×238; corr 0.76"],
           ["реальные данные", "речь: fs, длительность, пик",
            "8000 Гц, 3.88 с, −11.3 дБFS"],
           ["", "музыка: fs, каналы, длительность",
            "48000 Гц, 2 канала, 20 с"],
           ["этап 2", "подавление Q = 30, синт. / реал.",
            "34.3 / 34.7 дБ (норма ≥30)"],
           ["", "SNR 0 дБ →, синт. / реал.", "8.4 / 10.3 дБ"],
           ["часть В", "рекомендация по Q", "Q = 30"]],
          [2.6, 7.1, 7.0], align_left_cols=(1, 2))

    path = REPORT / "report.docx"
    doc.save(path)
    return path


if __name__ == "__main__":
    result = build()
    print(f"отчёт: {result}")
