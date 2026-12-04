import nolds
import numpy as np


class HRVAnalyzer:
    def calculate_time_domain(self, data: list) -> dict:
        y = np.asarray(data)

        mean = np.mean(y)
        sdnn = np.std(y, ddof=1)
        rmssd = np.sqrt(np.mean(np.diff(y) ** 2))  # TODO out
        cv = sdnn / mean * 100  # TODO out
        return {
            "mean": mean,
            "sdnn": sdnn,
            "rmssd": rmssd,
            "cv": cv,
        }

    def calculate_geometric(self, data: list) -> dict:
        y = np.asarray(data)
        counts, _ = np.histogram(y, bins=range(400, 1300, 50))  # TODO out
        am0 = np.max(counts) / len(y) * 100  # TODO out
        m0 = 975  # TODO out ??????????
        mx_dmn = np.count_nonzero(counts) * 50  # TODO out
        stress_index = am0 / (2 * m0 * mx_dmn) * 1000000  # TODO out
        return {
            "am0": am0,
            "m0": m0,
            "mx_dmn": mx_dmn,
            "stress_index": stress_index,
        }

    def calculate_spectral(self, data: list) -> dict:
        y = np.asarray(data)
        f_data = np.fft.fft((y - y.mean()) / y.max())
        frequency = np.fft.fftfreq(len(y))
        power = np.abs(f_data) ** 2  # TODO out
        hf = np.sum(power[(frequency >= 0.15) & (frequency < 0.4)])  # TODO out
        lf = np.sum(power[(frequency >= 0.04) & (frequency < 0.15)])  # TODO out
        vlf = np.sum(power[(frequency >= 0.015) & (frequency < 0.04)])  # TODO out
        ulf = np.sum(power[(frequency >= 0) & (frequency <= 0.015)])  # TODO out
        total = hf + lf + vlf + ulf
        return {
            "hf": hf / total,
            "lf": lf / total,
            "vlf": vlf / total,
            "ulf": ulf / total,
            "lf_hf": lf / hf,
            "centralization": (vlf + lf) / hf,
            "subcortical_activation": lf / vlf,
        }

    def calculate_nonlinear(self, data: list) -> dict:
        y = np.asarray(data)
        return {
            "hurst": nolds.hurst_rs(y),
            "dfa": nolds.dfa(y),
        }

    def analyze(self, data: list) -> dict:
        metrics = {}
        metrics.update(self.calculate_time_domain(data))
        metrics.update(self.calculate_geometric(data))
        metrics.update(self.calculate_spectral(data))
        metrics.update(self.calculate_nonlinear(data))

        return metrics
