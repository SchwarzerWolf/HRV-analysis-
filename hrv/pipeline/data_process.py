"""Data import and preprocessing for HRV analysis."""

from pathlib import Path
from venv import logger

import logging
import pandas as pd

from .source.config import HRVConfigDataProcessor


class DataProcessor:
    """Импорт, очистка и предварительная обработка данных HRV."""

    LOW_CLEAN = HRVConfigDataProcessor.outlier_min
    HIGH_CLEAN = HRVConfigDataProcessor.outlier_max
    THRESHOLD_FILTER = HRVConfigDataProcessor.extrasystole_treshold

    def __init__(self) -> None:
        """Инициализация обработчика данных с пустым состоянием."""
        self.raw_data = pd.Series(dtype=float)
        self.clean: list[float] = []
        self.filtered: list[float] = []
        self.series: pd.Series[float] = pd.Series(dtype=float)

    def read_data(self, file_path: str | Path) -> pd.Series[float]:
        """Чтение данных из CSV файла."""
        logging.info("Чтение данных из файла: {}", file_path)
        raw = pd.read_csv(file_path, header=None)[0]
        self.raw_data = raw
        return raw

    def clean_data(self) -> list[float]:
        """Очистка данных от выбросов."""
        if self.raw_data.empty:
            msg = "Нет исходных данных: сначала вызовите read_data()."
            raise ValueError(msg)
        self.clean = [v for v in self.raw_data if self.LOW_CLEAN <= v <= self.HIGH_CLEAN]
        return self.clean

    def cleaner_data(self) -> list[float]:
        """Алиас для совместимости с main.py (deprecated)."""
        return self.clean_data()

    def filter_data(self) -> list[float]:
        """Фильтрация экстрасистол."""
        if not self.clean:
            msg = "После очистки не осталось данных для фильтрации."
            raise ValueError(msg)
        filtered = [self.clean[0]]
        for interval in self.clean[1:]:
            if abs(interval - filtered[-1]) / filtered[-1] < self.THRESHOLD_FILTER:
                filtered.append(interval)
        self.filtered = filtered
        return filtered

    def prepare(self, file_path: str | Path) -> pd.Series[float]:
        """Подготовка данных к анализу: чтение, очистка, фильтрация."""
        self.read_data(file_path)
        self.clean_data()
        self.filter_data()
        self.series = pd.Series(self.filtered, dtype=float)
        return self.series
