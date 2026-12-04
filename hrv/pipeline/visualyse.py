import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.path import Path
from scipy.interpolate import CubicSpline

from pipeline.source.config import HRVConfig


class Visualyse:
    """построение графиков"""

    HIST_BINS = HRVConfig.hist_bins

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, name):
        plt.savefig(self.output_dir / name)
        plt.close()

    def plot_histogram(self, data, subject):
        plt.figure(figsize=(20, 8))
        plt.hist(data, bins=range(self.HIST_BINS[0], self.HIST_BINS[1], self.HIST_BINS[2]))
        self.save(f"hrv_hist_{subject}.png")

    def plot_autocorrelation(self, metrics, subject):
        acf = metrics["acf"]
        plt.figure(figsize=(20, 8))
        plt.stem(range(min(129, len(acf))), acf[:129])
        self.save(f"hrv_acf_{subject}.png")

    def plot_scatter(self, data, subject):
        y = np.asarray(data)
        plt.figure(figsize=(20, 8))
        plt.xlim(400, 1300)
        plt.ylim(400, 1300)
        plt.scatter(y[:299], y[1:300])
        plt.plot(range(400, 1300), range(400, 1300))
        ax = plt.gca()
        center = np.array([975, 975])
        ellipse = Ellipse(xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45)
        ax.add_patch(ellipse)
        self.save(f"hrv_scatter_{subject}.png")

    def plot_rhythmogram(self, data, subject):
        y = np.asarray(data)
        time = np.concatenate(([0], np.cumsum(y[:-1]))) / 1000
        plt.figure(figsize=(20, 8))
        plt.scatter(time, y)
        plt.plot(time, y)
        plt.title("Кардиоритмограмма")
        self.save(f"hrv_rhythmogram_{subject}.png")

    def plot_pulsogram(self, data, subject):
        y = np.asarray(data)
        time = np.concatenate(([0], np.cumsum(y[:-1]))) / 1000
        x_new = np.arange(0, time[-1], 3)
        spline = CubicSpline(time, y)
        y_new = spline(x_new)
        plt.figure(figsize=(20, 8))
        plt.plot(x_new, y_new)
        plt.scatter(x_new, y_new)
        plt.title("Пульсограмма")
        self.save(f"hrv_pulsogram_{subject}.png")

    def plot_spectrum(self, data, subject):
        y = np.asarray(data)
        f_data = np.fft.fft((y - y.mean()) / y.max())
        frequency = np.fft.fftfreq(len(y))
        half = len(frequency) // 2
        power = 2 * np.abs(f_data[:half] ** 2)
        plt.figure(figsize=(20, 8))
        plt.plot(frequency[:half], power)
        self.save(f"hrv_spectrum_{subject}.png")

    def plot_all(self, data, subject, metrics):
        self.plot_histogram(data, subject)
        self.plot_autocorrelation(metrics, subject)
        self.plot_scatter(data, subject)
        self.plot_rhythmogram(data, subject)
        self.plot_pulsogram(data, subject)
        self.plot_spectrum(data, subject)
