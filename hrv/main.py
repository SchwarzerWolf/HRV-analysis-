"""Main entry point for HRV analysis."""

from pathlib import Path

from loguru import logger

from hrv.pipeline.analyser import HRVAnalyser
from hrv.pipeline.data_process import DataProcessor
from hrv.pipeline.process_pipe import HRVPipeline
from hrv.pipeline.report import SummaryWriter
from hrv.pipeline.visualyse import Visualyse

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR.parent / "output"
SUMMARY_FILE = OUTPUT_DIR / "hrv_summary.txt"


def build_pipeline() -> HRVPipeline:
    """Собирает пайплайн из зависимостей."""
    return HRVPipeline(
        processor=DataProcessor(),
        analyser=HRVAnalyser(),
        visualizer=Visualyse(str(OUTPUT_DIR)),
    )


def main() -> None:
    """Run the HRV analysis pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.glob("*.csv"))
    if not files:
        logger.error("CSV-файлы не найдены в {}", DATA_DIR)
        return

    reports = build_pipeline().run(files)
    if not reports:
        logger.warning("Ни один файл не удалось обработать.")
        return

    SummaryWriter(SUMMARY_FILE).write(reports)
    logger.info("Анализ завершён: обработано {} из {}", len(reports), len(files))


if __name__ == "__main__":
    main()
