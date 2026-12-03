import pandas as pd


class DataImporter:
    def __init__(self, file_path: str) -> None:
        """Initialize a data processor for the given data file."""
        self.file_path = file_path

    @staticmethod
    def _read_data(self) -> str:
        """чтение данных из CSV файла"""
        if self.file_path.is_file():
            raw_data = pd.read_csv(self.file_path, header=None)[0]
            read_inter = f"Прочитано интервалов: {raw_data.size}."
            return read_inter
        fail_inter = f"Файл не найден: {raw_data.size}."
        return fail_inter
