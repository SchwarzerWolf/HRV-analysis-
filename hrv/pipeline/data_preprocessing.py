from pathlib import Path
from pipelne.sources.data_importer import DataImporter
import pandas as pd


"""
очистка данных от выбросов и фильтация экстрасистол
"""


class Data_preprocess(DataImporter):
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path

    def _cleaner_data(self, raw_data):
        """ удаление выбросов из данных """
           
    def _filter_data(self) -> None:
        """фильтрация экстрасистол"""
    
