"""Configuration parameters for HRV analysis."""

from pathlib import Path
from typing import ClassVar


class HRVConfigDataProcessor:
    """Configuration parameters for HRV data processing."""

    outlier_min: float = 300
    outlier_max: float = 2000
    extrasystole_treshold: float = 0.2


class HRVConfigPlot:
    """Configuration parameters for HRV plotting."""

    plot_histogram_figure_xy: tuple = (20, 8)
    plot_autocorrelation_figure_xy: tuple = (20, 8)


class HRVConfigData:
    """Define project directories and data paths."""

    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR.parent / "output"


class HRVConfig:
    """Configuration parameters for HRV analysis."""

    outlier_min: float = 300
    outlier_max: float = 2000
    extrasystole_treshold: float = 0.2

    m0: int = 975
    hist_bins: tuple = (400, 1300, 50)  # start, stop, step
    bands: ClassVar[dict] = {
        "ulf": (0.0, 0.015),
        "vlf": (0.015, 0.04),
        "lf": (0.04, 0.15),
        "hf": (0.15, 0.4),
    }

    sdnn_low: float = 70
    sdnn_high: float = 100
    inn_stress: float = 35
    inn_relax: float = 30

    figures_dir: str = "output"
    reports_dir: str = "output"
