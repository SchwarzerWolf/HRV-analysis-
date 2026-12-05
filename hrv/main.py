"""Main entry point for HRV analysis."""

from pathlib import Path

import pandas as pd
from loguru import logger

from hrv.pipeline.data_process import DataProcessor
from hrv.pipeline.hrv_analyser import HRVAnalyser
from hrv.pipeline.visualyse import Visualyse

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR.parent / "output"

SUMMARY_FILE = OUTPUT_DIR / "hrv_summary.txt"


def main():
    """Run the HRV analysis pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        logger.error("CSV-файлы не найдены.")
        return

    analyzer = HRVAnalyser()
    visualizer = Visualyse(OUTPUT_DIR)

    summary = []

    for file in files:
        logger.info(f"\n{'=' * 50}")
        logger.info(f"Обработка файла: {file.name}")
        logger.info(f"{'=' * 50}")

        # Data preprocessing
        processor = DataProcessor()

        processor.read_data(file_path=file)
        processor.cleaner_data()
        processor.filter_data()

        data = pd.Series(processor.filtered)
        processor.series = data

        # HRV analysis
        result = analyzer.analyze(data)

        # Visualization
        visualizer.plot_all(data, file.stem, result)

        # Collect results
        summary.append(
            {
                "file": file.name,
                "read": len(processor.raw_data),
                "clean": len(processor.clean),
                "filtered": len(processor.filtered),
                "results": result,
            }
        )

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        for item in summary:
            f.write(f"\n{'=' * 50}\n")
            f.write(f"Файл: {item['file']}\n")
            f.write(f"{'=' * 50}\n")

            f.write(f"Прочитано интервалов: {item['read']}\n")
            f.write(f"Удалено выбросов: {item['read'] - item['clean']}\n")
            f.write(f"Удалено экстрасистол: {item['clean'] - item['filtered']}\n")

            f.write("\nПоказатели HRV:\n")

            for key, value in item["results"].items():
                if key == "acf":
                    continue

                f.write(f"{key}: {value}\n")

    print("\nАнализ завершён.")
    print(f"Результаты сохранены: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
