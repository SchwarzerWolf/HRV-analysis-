"""HRV metrics calculation and physiological state interpretation."""

import nolds
import numpy as np

from hrv.pipeline.source.config import HRVConfig


class HRVAnalyser:
    """Calculate and interpret heart rate variability metrics."""

    ULF_BAND = HRVConfig.bands["ulf"]
    VLF_BAND = HRVConfig.bands["vlf"]
    LF_BAND = HRVConfig.bands["lf"]
    HF_BAND = HRVConfig.bands["hf"]
    HIST_BINS = HRVConfig.hist_bins
    MO = HRVConfig.m0

    SDNN_LOW = HRVConfig.sdnn_low
    SDNN_HIGH = HRVConfig.sdnn_high
    INN_STRESS = HRVConfig.inn_stress
    INN_RELAX = HRVConfig.inn_relax

    def calculate_time_domain(self, data: list) -> dict:
        """Calculate time-domain HRV metrics."""
        y = np.asarray(data)
        mean = np.mean(y)
        sdnn = np.std(y, ddof=1)
        rmssd = np.sqrt(np.mean(np.diff(y) ** 2))
        cv = sdnn / mean * 100
        return {
            "mean": mean,
            "sdnn": sdnn,
            "rmssd": rmssd,
            "cv": cv,
        }

    def calculate_geometric(self, data: list) -> dict:
        """Calculate geometric HRV metrics."""
        y = np.asarray(data)
        counts, _ = np.histogram(
            y,
            bins=range(
                self.HIST_BINS[0],
                self.HIST_BINS[1],
                self.HIST_BINS[2],
            ),
        )
        am0 = np.max(counts) / len(y) * 100
        # m0 = 975 ??????????
        mx_dmn = np.count_nonzero(counts) * 50
        stress_index = am0 / (2 * self.MO * mx_dmn) * 1000000
        return {
            "am0": am0,
            "m0": self.MO,
            "mx_dmn": mx_dmn,
            "stress_index": stress_index,
        }

    def calculate_spectral(self, data: list) -> dict:
        """Calculate spectral HRV metrics."""
        y = np.asarray(data)
        f_data = np.fft.fft((y - y.mean()) / y.max())
        frequency = np.fft.fftfreq(len(y))
        power = np.abs(f_data) ** 2
        hf = np.sum(power[(frequency >= self.HF_BAND[0]) & (frequency < self.HF_BAND[1])])
        lf = np.sum(power[(frequency >= self.LF_BAND[0]) & (frequency < self.LF_BAND[1])])
        vlf = np.sum(power[(frequency >= self.VLF_BAND[0]) & (frequency < self.VLF_BAND[1])])
        ulf = np.sum(power[(frequency >= self.ULF_BAND[0]) & (frequency <= self.ULF_BAND[1])])
        total = hf + lf + vlf + ulf
        x = y - y.mean()
        acf = np.correlate(x, x, mode="full")[x.size - 1 :] / np.sum(x**2)
        return {
            "hf": hf / total,
            "lf": lf / total,
            "vlf": vlf / total,
            "ulf": ulf / total,
            "lf_hf": lf / hf,
            "centralization": (vlf + lf) / hf,
            "subcortical_activation": lf / vlf,
            "acf": acf,
            "acf_lag_1": acf[1],
        }

    def calculate_nonlinear(self, data: list) -> dict:
        """Calculate nonlinear HRV metrics."""
        y = np.asarray(data)
        return {
            "hurst": nolds.hurst_rs(y),
            "dfa": nolds.dfa(y),
        }

    def interpret_state(self, sdnn: float, stress_index: float) -> str:
        """Interpret physiological state based on HRV metrics."""
        if sdnn < self.SDNN_LOW:
            state = "сниженная вариабельность"
        elif sdnn > self.SDNN_HIGH:
            state = "нормальная вариабельность"
        else:
            state = "повышенная вариабельность"

        if stress_index > self.INN_STRESS:
            state += ", напряжение"
        elif stress_index < self.INN_RELAX:
            state += ", расслабление"
        return state

    def analyse(self, data: list) -> dict:
        """Perform comprehensive HRV analysis and return metrics."""
        metrics = {}
        metrics.update(self.calculate_time_domain(data))
        metrics.update(self.calculate_geometric(data))
        metrics.update(self.calculate_spectral(data))
        metrics.update(self.calculate_nonlinear(data))
        metrics["state"] = self.interpret_state(metrics["sdnn"], metrics["stress_index"])

        return metrics
