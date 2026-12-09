"""Оркестрация пайплайна: препроцессинг → анализ → визуализация."""

from collections.abc import Iterable
from pathlib import Path

from loguru import logger

from .analyser import HRVAnalyser
from .data_process import DataProcessor
from .report import FileReport
from .visualyse import Visualyse


class HRVPipeline:
    """Обрабатывает набор файлов: очистка, метрики, графики."""

    def __init__(
        self,
        processor: DataProcessor,
        analyser: HRVAnalyser,
        visualizer: Visualyse,
    ) -> None:
        """Принимает зависимости через конструктор (внедрение зависимостей)."""
        self._processor = processor
        self._analyser = analyser
        self._visualizer = visualizer

    def process_file(self, file_path: Path) -> FileReport:
        """Обрабатывает один файл и возвращает отчёт по нему."""
        logger.info("Обработка файла: {}", file_path.name)
        series = self._processor.prepare(file_path)
        metrics = self._analyser.analyse(series)
        self._visualizer.plot_all(series, file_path.stem, metrics)
        return FileReport(
            file_name=file_path.name,
            n_read=len(self._processor.raw_data),
            n_clean=len(self._processor.clean),
            n_filtered=len(self._processor.filtered),
            metrics=metrics,
        )

    def run(self, files: Iterable[Path]) -> list[FileReport]:
        """Последовательно обрабатывает файлы, пропуская упавшие."""
        reports: list[FileReport] = []
        for file_path in files:
            try:
                reports.append(self.process_file(file_path))
            except (OSError, ValueError) as exc:
                logger.exception("Файл {} пропущен: {}", file_path.name, exc)
        return reports
