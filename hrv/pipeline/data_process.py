from pathlib import Path

import pandas as pd
from pipeline.source.config import HRVConfig


class DataImporter:
    LOW_CLEAN = HRVConfig.outlier_min
    HIGH_CLEAN = HRVConfig.outlier_max
    TRESHHOLD_FILTER = HRVConfig.extrasystole_threshold


    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        self.raw_data = None
        self.clean = None
        self.filtered = None
        self.series = None

    def read_data(self) -> str:
        """чтение данных из CSV файла"""
        raw_data = pd.read_csv(self.file_path, header=None)[0]
        self.raw_data = raw_data
        return raw_data

    def cleaner_data(self) -> list:
        self.clean = [v for v in self.raw_data if self.LOW_CLEAN <= v <= self.HIGH_CLEAN]
        return self.clean

    def filter_data(self) -> list:
        """фильтрация экстрасистол"""
        filtered = [self.clean[0]]
        for i in self.clean[1:]:
            if abs(i - filtered[-1]) / filtered[-1] < self.TRESHHOLD_FILTER:
                filtered.append(i)
        self.filtered = filtered
        return filtered

    def prepare(self) -> pd.Series:
        """подготовка данных к анализу"""
        self.read_data()
        self.cleaner_data()
        self.filter_data()
        self.series = pd.Series(self.filtered)
        return self.series
