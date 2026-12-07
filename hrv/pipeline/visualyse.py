"""Module for visualizing heart rate variability (HRV) data."""

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

from hrv.pipeline.source.config import HRVConfig, HRVConfigPlot

now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


class Visualyse:
    """построение графиков."""

    HIST_BINS = HRVConfig.hist_bins
    HIST_FIGURE_XY = HRVConfigPlot.plot_histogram_figure_xy

    def __init__(self, output_dir: str):
        """Initialize the Visualyse class with the output directory."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, name: str) -> None:
        """Save the current plot to the output directory."""
        path = self.output_dir / name
        plt.savefig(path)
        plt.close()
        logger.info("Сохранение графика: {}", name)

    def plot_histogram(self, data: list, subject: str) -> None:
        """Plot histogram of HRV data."""
        plt.figure(figsize=(self.HIST_FIGURE_XY[0], self.HIST_FIGURE_XY[1]))
        plt.hist(data, bins=range(self.HIST_BINS[0], self.HIST_BINS[1], self.HIST_BINS[2]))
        self.save(f"hrv_hist_{subject}_{now}.png")

    def plot_autocorrelation(self, metrics: dict, subject: str) -> None:
        """Plot autocorrelation function of HRV data."""
        acf = metrics["acf"]
        plt.figure(figsize=(20, 8))
        plt.stem(range(min(129, len(acf))), acf[:129])
        self.save(f"hrv_acf_{subject}_{now}.png")

    def plot_scatter(self, data: list, subject: str) -> None:
        """Plot scatter plot of HRV data."""
        y = np.asarray(data)
        plt.figure(figsize=(20, 8))
        plt.xlim(400, 1300)
        plt.ylim(400, 1300)
        plt.scatter(y[:299], y[1:300])
        plt.plot(range(400, 1300), range(400, 1300))
        ax = plt.gca()
        ellipse = Ellipse(
            xy=(975, 975),
            width=300,
            height=110,
            edgecolor="r",
            fc="None",
            ls="solid",
            lw=3,
            angle=45,
        )
        ax.add_patch(ellipse)
        self.save(f"hrv_scatter_{subject}_{now}.png")

    def plot_rhythmogram(self, data: list, subject: str) -> None:
        """Plot rhythmogram of HRV data."""
        y = np.asarray(data)
        time = np.concatenate(([0], np.cumsum(y[:-1]))) / 1000
        plt.figure(figsize=(20, 8))
        plt.scatter(time, y)
        plt.plot(time, y)
        plt.title("Кардиоритмограмма")
        self.save(f"hrv_rhythmogram_{subject}_{now}.png")

    def plot_pulsogram(self, data: list, subject: str) -> None:
        """Plot pulsogram of HRV data."""
        y = np.asarray(data)
        time = np.concatenate(([0], np.cumsum(y[:-1]))) / 1000
        x_new = np.arange(0, time[-1], 3)
        spline = CubicSpline(time, y)
        y_new = spline(x_new)
        plt.figure(figsize=(20, 8))
        plt.plot(x_new, y_new)
        plt.scatter(x_new, y_new)
        plt.title("Пульсограмма")
        self.save(f"hrv_pulsogram_{subject}_{now}.png")

    def plot_spectrum(self, data: list, subject: str) -> None:
        """Plot frequency spectrum of HRV data."""
        y = np.asarray(data)
        f_data = np.fft.fft((y - y.mean()) / y.max())
        frequency = np.fft.fftfreq(len(y))
        half = len(frequency) // 2
        power = 2 * np.abs(f_data[:half] ** 2)
        plt.figure(figsize=(20, 8))
        plt.plot(frequency[:half], power)
        self.save(f"hrv_spectrum_{subject}_{now}.png")

    def plot_all(self, data: list, subject: str, metrics: dict) -> None:
        """Plot all HRV visualizations."""
        self.plot_histogram(data, subject)
        self.plot_autocorrelation(metrics, subject)
        self.plot_scatter(data, subject)
        self.plot_rhythmogram(data, subject)
        self.plot_pulsogram(data, subject)
        self.plot_spectrum(data, subject)
        logger.info("Графики сохранены: {}", self.output_dir)
