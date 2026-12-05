"""Data import and preprocessing for HRV analysis."""

from typing import Any

import pandas as pd
from pandas import Series

from hrv.pipeline.source.config import HRVConfig


class DataProcessor:
    """Import, clean, and preprocess HRV interval data."""

    LOW_CLEAN = HRVConfig.outlier_min
    HIGH_CLEAN = HRVConfig.outlier_max
    TRESHHOLD_FILTER = HRVConfig.extrasystole_threshold

    def __init__(self) -> None:
        """Initialize the data processor."""
        self.raw_data = None
        self.clean = None
        self.filtered = None
        self.series = None

    def read_data(self, file_path: str) -> Series[Any]:
        """Чтение данных из CSV файла."""
        print(f"Чтение данных из файла: {file_path}")
        self.raw_data = pd.read_csv(file_path, header=None)[0]
        return self.raw_data

    def cleaner_data(self) -> Any:
        """Очистка данных от выбросов."""
        self.clean = [v for v in self.raw_data if self.LOW_CLEAN <= v <= self.HIGH_CLEAN]
        return self.clean

    def filter_data(self) -> Any:
        """Фильтрация экстрасистол."""
        filtered = [self.clean[0]]

        for i in self.clean[1:]:
            if abs(i - filtered[-1]) / filtered[-1] < self.TRESHHOLD_FILTER:
                filtered.append(i)

        self.filtered = filtered
        return filtered

    def prepare(self) -> Series[Any]:
        """Подготовка данных к анализу."""
        self.read_data()
        self.cleaner_data()
        self.filter_data()
        self.series = Series(self.filtered)
        return self.series
