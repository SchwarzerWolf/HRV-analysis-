"""Отчёт по результатам анализа."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass()
class FileReport:
    """Результаты анализа одного файла."""

    file_name: str
    n_read: int
    n_clean: int
    n_filtered: int
    metrics: dict[str, Any]


class SummaryWriter:
    """Пишет текстовый сводный отчёт по обработанным файлам."""

    SEPARATOR: str = "=" * 50

    def __init__(self, output_path: Path) -> None:
        """Инициализирует писатель отчётов путём к итоговому файлу."""
        self._output_path = output_path

    def write(self, reports: FileReport) -> None:
        """Сохраняет сводный отчёт по всем файлам."""
        text = "".join(self._format_report(report) for report in reports)
        self._output_path.write_text(text, encoding="utf-8")
        logger.info("Отчёт сохранён: {}", self._output_path)

    def _format_report(self, report: FileReport) -> str:
        """Форматирует отчёт по одному файлу."""
        lines = [
            self.SEPARATOR,
            f"Файл: {report.file_name}",
            self.SEPARATOR,
            f"Прочитано интервалов: {report.n_read}",
            f"Удалено выбросов: {report.n_read - report.n_clean}",
            f"Удалено экстрасистол: {report.n_clean - report.n_filtered}",
            "",
            "Показатели HRV:",
        ]
        for key, value in report.metrics.items():
            # acf (ndarray) пропускается по типу, а не по имени ключа
            if isinstance(value, (int, float, str)):
                lines.append(f"{key}: {value}")
        return "\n".join(lines) + "\n"
