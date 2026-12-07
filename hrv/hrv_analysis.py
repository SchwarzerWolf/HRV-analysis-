"""Анализ вариабельности сердечного ритма HRV по рядам RR-интервалов."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import nolds
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

FloatArray = NDArray[np.float64]

MIN_RR_INTERVAL_MS: float = 300.0
MAX_RR_INTERVAL_MS: float = 2000.0
MAX_EXTRASISTOLE_REL_DIFF: float = 0.2
MIN_SERIES_LENGTH: int = 2

HISTOGRAM_BINS: list[float] = [float(value) for value in range(400, 1351, 50)]
HISTOGRAM_BIN_WIDTH: int = 50
STRESS_INDEX_SCALE: float = 1_000_000.0

MAX_ACF_LAG: int = 128

SCATTER_LIMIT_MIN: float = 400.0
SCATTER_LIMIT_MAX: float = 1300.0
SCATTER_ELLIPSE_CENTER: tuple[float, float] = (975.0, 975.0)
SCATTER_ELLIPSE_WIDTH: float = 300.0
SCATTER_ELLIPSE_HEIGHT: float = 110.0
SCATTER_ELLIPSE_ANGLE: float = 45.0

PULSOGRAM_STEP_SEC: int = 3
MIN_PULSOGRAM_POINTS: int = 3

HF_MIN_FREQ: float = 0.15
HF_MAX_FREQ: float = 0.4
LF_MIN_FREQ: float = 0.04
LF_MAX_FREQ: float = 0.15
VLF_MIN_FREQ: float = 0.015
VLF_MAX_FREQ: float = 0.04
ULF_MIN_FREQ: float = 0.0
ULF_MAX_FREQ: float = 0.015

SDNN_LOW_THRESHOLD: float = 70.0
SDNN_NORMAL_THRESHOLD: float = 100.0
STRESS_LOW_THRESHOLD: float = 30.0
STRESS_HIGH_THRESHOLD: float = 35.0

INPUT_DIR: Path = Path("hrv/data")
OUTPUT_DIR: Path = Path("output")


class RRSeries:
    """Ряд RR-интервалов с фильтрацией и расчётом показателей HRV."""

    def __init__(self, subject: str, raw_series: FloatArray) -> None:
        """Инициализирует ряд RR-интервалов и выполняет его фильтрацию.

        Args:
            subject: Идентификатор обследуемого (имя файла без расширения).
            raw_series: Исходный массив RR-интервалов.
        """
        self.subject = subject
        self.raw_series = raw_series
        filtered_by_minmax, self.removed_minmax = self._filter_raw_data(raw_series)
        self.filtered_rr, self.removed_extrasystoles = self._filter_by_extrasystoles(
            filtered_by_minmax,
        )

    @classmethod
    def from_file(cls, file_path: Path) -> RRSeries:
        """Загружает ряд RR-интервалов из файла.

        Args:
            file_path: Путь к файлу с RR-интервалами.

        Returns:
            Экземпляр RRSeries с загруженными и отфильтрованными данными.

        Raises:
            ValueError: Если не удалось прочитать файл.
        """
        try:
            raw_column = pd.read_csv(file_path, header=None)[0]
            raw_series = np.asarray(raw_column.to_numpy(dtype=float), dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"Не удалось прочитать файл {file_path}: {exc}") from exc

        return cls(subject=file_path.stem, raw_series=raw_series)

    @staticmethod
    def _filter_raw_data(raw_series: FloatArray) -> tuple[FloatArray, int]:
        """Фильтрует данные по границам допустимого интервала.

        Args:
            raw_series: Исходный массив RR-интервалов.

        Returns:
            Кортеж из отфильтрованного массива и числа удалённых интервалов.
        """
        boundary_mask = (raw_series >= MIN_RR_INTERVAL_MS) & (raw_series <= MAX_RR_INTERVAL_MS)
        filtered_by_minmax = raw_series[boundary_mask]
        num_removed = int(raw_series.size - filtered_by_minmax.size)
        return filtered_by_minmax, num_removed

    @staticmethod
    def _filter_by_extrasystoles(
        filtered_by_minmax: FloatArray,
    ) -> tuple[FloatArray, int]:
        """Фильтрует данные по относительному порогу отличия соседних интервалов.

        Args:
            filtered_by_minmax: Ряд после фильтрации по границам.

        Returns:
            Кортеж из отфильтрованного массива и числа удалённых интервалов.
        """
        if filtered_by_minmax.size == 0:
            return np.array([], dtype=np.float64), 0

        filtered: list[float] = [float(filtered_by_minmax[0])]
        for current in filtered_by_minmax[1:]:
            previous = filtered[-1]
            if abs(float(current) - previous) / previous < MAX_EXTRASISTOLE_REL_DIFF:
                filtered.append(float(current))

        filtered_rr = np.array(filtered, dtype=np.float64)
        num_removed = int(filtered_by_minmax.size - filtered_rr.size)
        return filtered_rr, num_removed

    def count_stat(
        self,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Рассчитывает временные и статистические показатели HRV.

        Returns:
            Среднее, SDNN, CV, RMSSD, мода, амплитуда моды,
            вариационный размах и индекс напряжения.

        Raises:
            ValueError: Если ряд содержит меньше двух интервалов.
        """
        if len(self.filtered_rr) < MIN_SERIES_LENGTH:
            raise ValueError("Недостаточно интервалов для расчёта статистик")

        mean_val = float(np.mean(self.filtered_rr))
        sdnn = float(np.std(self.filtered_rr, ddof=1))
        cv = sdnn / mean_val * 100.0
        rmssd = float(np.sqrt(np.mean(np.diff(self.filtered_rr) ** 2)))

        histogram, bin_edges = np.histogram(
            self.filtered_rr,
            bins=HISTOGRAM_BINS,
        )
        mode_bin = int(np.argmax(histogram))
        mode = float((bin_edges[mode_bin] + bin_edges[mode_bin + 1]) / 2.0)
        mode_amplitude = float(np.max(histogram)) / len(self.filtered_rr) * 100.0

        nonzero_bins = np.flatnonzero(histogram)
        if len(nonzero_bins) == 0:
            variation_scope = 0.0
        else:
            variation_scope = float(
                (nonzero_bins[-1] - nonzero_bins[0] + 1) * HISTOGRAM_BIN_WIDTH,
            )

        if mode == 0.0 or variation_scope == 0.0:
            stress_idx = float(np.nan)
        else:
            stress_idx = mode_amplitude / (2.0 * mode * variation_scope) * STRESS_INDEX_SCALE

        return (
            round(mean_val, 2),
            round(sdnn, 2),
            round(cv, 2),
            round(rmssd, 2),
            round(mode, 2),
            round(mode_amplitude, 4),
            round(variation_scope, 2),
            round(stress_idx, 2),
        )

    def count_acf(self) -> FloatArray:
        """Рассчитывает автокорреляционную функцию RR-ряда.

        Returns:
            Массив значений автокорреляции.
        """
        centered_rr = self.filtered_rr - np.mean(self.filtered_rr)
        denominator = float(np.sum(centered_rr**2))

        if denominator == 0.0:
            return np.full(
                min(len(self.filtered_rr), MAX_ACF_LAG + 1),
                np.nan,
                dtype=np.float64,
            )

        acf = (
            np.correlate(centered_rr, centered_rr, mode="full")[len(centered_rr) - 1 :]
            / denominator
        )
        return np.asarray(acf, dtype=np.float64)

    def compute_fft_power(self) -> tuple[FloatArray, FloatArray]:
        """Вычисляет частоты и спектр мощности нормализованного RR-ряда.

        Returns:
            Кортеж из массива частот и массива мощности спектра.
        """
        normalized_rr = (self.filtered_rr - np.mean(self.filtered_rr)) / np.max(
            self.filtered_rr,
        )
        fft_data = np.fft.fft(normalized_rr)
        frequencies = np.asarray(np.fft.fftfreq(len(self.filtered_rr)), dtype=np.float64)
        power = np.asarray(np.abs(fft_data) ** 2, dtype=np.float64)
        return frequencies, power

    def count_spectrum(
        self,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Рассчитывает спектральные характеристики RR-ряда.

        Returns:
            Доли HF, LF, VLF, ULF, индекс централизации,
            индекс вагосимпатического взаимодействия (LF/HF)
            и индекс активации подкорковых нервных центров.
        """
        frequencies, power = self.compute_fft_power()

        hf = float(np.sum(power[(frequencies >= HF_MIN_FREQ) & (frequencies < HF_MAX_FREQ)]))
        lf = float(np.sum(power[(frequencies >= LF_MIN_FREQ) & (frequencies < LF_MAX_FREQ)]))
        vlf = float(
            np.sum(power[(frequencies >= VLF_MIN_FREQ) & (frequencies < VLF_MAX_FREQ)]),
        )
        ulf = float(
            np.sum(power[(frequencies >= ULF_MIN_FREQ) & (frequencies <= ULF_MAX_FREQ)]),
        )

        total = hf + lf + vlf + ulf
        if total == 0.0:
            nan = float(np.nan)
            return (nan, nan, nan, nan, nan, nan, nan)

        hf_ratio = hf / total
        lf_ratio = lf / total
        vlf_ratio = vlf / total
        ulf_ratio = ulf / total

        centralization_index = (vlf + lf) / hf if hf != 0.0 else float(np.nan)
        lfhf = lf / hf if hf != 0.0 else float(np.nan)
        subcortical_activation = lf / vlf if vlf != 0.0 else float(np.nan)

        return (
            round(hf_ratio, 2),
            round(lf_ratio, 2),
            round(vlf_ratio, 2),
            round(ulf_ratio, 2),
            round(centralization_index, 2),
            round(lfhf, 2),
            round(subcortical_activation, 2),
        )

    def count_nonlinear(self) -> tuple[float, float]:
        """Рассчитывает нелинейные характеристики RR-ряда.

        Returns:
            Индекс Херста и показатель DFA.
        """
        hurst_index = float(nolds.hurst_rs(self.filtered_rr))
        fluctuation = float(nolds.dfa(self.filtered_rr))
        return round(hurst_index, 2), round(fluctuation, 2)

    @staticmethod
    def define_state(sdnn: float, stress_idx: float) -> str:
        """Определяет состояние по SDNN и индексу напряжения.

        Args:
            sdnn: Среднеквадратическое отклонение RR-интервалов.
            stress_idx: Индекс напряжения регуляторных систем.

        Returns:
            Текстовая характеристика состояния.
        """
        if sdnn < SDNN_LOW_THRESHOLD:
            state = "сниженная вариабельность"
        elif sdnn < SDNN_NORMAL_THRESHOLD:
            state = "нормальная вариабельность"
        else:
            state = "повышенная вариабельность"

        if stress_idx > STRESS_HIGH_THRESHOLD:
            state += ", напряжение"
        elif stress_idx < STRESS_LOW_THRESHOLD:
            state += ", расслабление"

        return state


def plot_histogram(filtered_rr: FloatArray, file_name: str) -> None:
    """Строит и сохраняет гистограмму распределения RR-интервалов.

    Args:
        filtered_rr: Данные после фильтрации.
        file_name: Имя файла для сохранения графика.
    """
    plt.figure(figsize=(20, 8))
    plt.hist(filtered_rr, bins=HISTOGRAM_BINS)
    plt.savefig(OUTPUT_DIR / f"hrv_hist_{file_name}.png")
    plt.close()


def plot_acf(acf: FloatArray, file_name: str) -> None:
    """Строит и сохраняет график автокорреляционной функции.

    Args:
        acf: Массив значений автокорреляции.
        file_name: Имя файла для сохранения графика.
    """
    plt.figure(figsize=(60, 30))
    lags = np.arange(min(MAX_ACF_LAG + 1, len(acf)))
    plt.stem(lags, acf[: len(lags)])
    plt.savefig(OUTPUT_DIR / f"hrv_acf_{file_name}.png")
    plt.close()


def plot_scatter(filtered_rr: FloatArray, file_name: str) -> None:
    """Строит и сохраняет скаттер плот RR-интервалов.

    Args:
        filtered_rr: Данные после фильтрации.
        file_name: Имя файла для сохранения графика.
    """
    x_data = filtered_rr[:-1]
    y_data = filtered_rr[1:]

    plt.figure(figsize=(20, 8))
    plt.xlim(SCATTER_LIMIT_MIN, SCATTER_LIMIT_MAX)
    plt.ylim(SCATTER_LIMIT_MIN, SCATTER_LIMIT_MAX)
    plt.scatter(x_data, y_data)
    plt.plot(
        [SCATTER_LIMIT_MIN, SCATTER_LIMIT_MAX],
        [SCATTER_LIMIT_MIN, SCATTER_LIMIT_MAX],
    )

    ax = plt.gca()
    ellipse = Ellipse(
        xy=SCATTER_ELLIPSE_CENTER,
        width=SCATTER_ELLIPSE_WIDTH,
        height=SCATTER_ELLIPSE_HEIGHT,
        edgecolor="r",
        fc="None",
        ls="solid",
        lw=3,
        angle=SCATTER_ELLIPSE_ANGLE,
    )
    ax.add_patch(ellipse)

    plt.savefig(OUTPUT_DIR / f"hrv_scatter_{file_name}.png")
    plt.close()


def plot_rhythmogram(filtered_rr: FloatArray, file_name: str) -> None:
    """Строит и сохраняет кардиоритмограмму.

    Args:
        filtered_rr: Данные после фильтрации.
        file_name: Имя файла для сохранения графика.
    """
    timestamps = np.cumsum(np.insert(filtered_rr[:-1], 0, 0.0)) / 1000.0

    plt.figure(figsize=(20, 8))
    plt.scatter(timestamps, filtered_rr)
    plt.plot(timestamps, filtered_rr)
    plt.title("Кардиоритмограмма")
    plt.savefig(OUTPUT_DIR / f"hrv_rhythmogram_{file_name}.png")
    plt.close()


def plot_pulsogram(filtered_rr: FloatArray, file_name: str) -> None:
    """Строит и сохраняет пульсограмму.

    Args:
        filtered_rr: Данные после фильтрации.
        file_name: Имя файла для сохранения графика.
    """
    if len(filtered_rr) < MIN_PULSOGRAM_POINTS:
        return

    timestamps = np.cumsum(np.insert(filtered_rr[:-1], 0, 0.0)) / 1000.0
    spline = CubicSpline(timestamps, filtered_rr)
    new_timestamps = np.arange(0, timestamps[-1], PULSOGRAM_STEP_SEC)
    new_values = spline(new_timestamps)

    plt.figure(figsize=(20, 8))
    plt.plot(new_timestamps, new_values)
    plt.scatter(new_timestamps, new_values)
    plt.title("Пульсограмма")
    plt.savefig(OUTPUT_DIR / f"hrv_pulsogram_{file_name}.png")
    plt.close()


def plot_spectrum(series: RRSeries) -> None:
    """Строит и сохраняет спектр мощности RR-ряда.

    Args:
        series: Объект ряда RR-интервалов.
    """
    frequencies, power = series.compute_fft_power()
    half_length = len(series.filtered_rr) // 2

    plt.figure(figsize=(20, 8))
    plt.plot(frequencies[:half_length], 2.0 * power[:half_length])
    plt.savefig(OUTPUT_DIR / f"hrv_spectrum_{series.subject}.png")
    plt.close()


def save_plots(series: RRSeries, acf: FloatArray) -> None:
    """Сохраняет все графики для обработанного ряда RR-интервалов.

    Args:
        series: Объект ряда RR-интервалов.
        acf: Массив значений автокорреляции.
    """
    plot_histogram(series.filtered_rr, series.subject)
    plot_acf(acf, series.subject)
    plot_scatter(series.filtered_rr, series.subject)
    plot_rhythmogram(series.filtered_rr, series.subject)
    plot_pulsogram(series.filtered_rr, series.subject)
    plot_spectrum(series)


def process_file(file_path: Path) -> dict[str, object] | None:
    """Обрабатывает один файл с RR-интервалами.

    Args:
        file_path: Путь к исходному файлу.

    Returns:
        Словарь с рассчитанными показателями или None,
        если обработка файла невозможна.
    """
    print("=====", file_path, "=====")

    try:
        series = RRSeries.from_file(file_path)

        print("Прочитано интервалов:", series.raw_series.size)
        print("Удалено выбросов:", series.removed_minmax)
        print("Удалено экстрасистол:", series.removed_extrasystoles)

        if len(series.filtered_rr) < MIN_SERIES_LENGTH:
            print("Недостаточно данных после фильтрации.")
            return None

        (
            mean_val,
            sdnn,
            cv,
            rmssd,
            mode,
            mode_amplitude,
            variation_scope,
            stress_idx,
        ) = series.count_stat()

        print("Среднее значение:", mean_val)
        print("Среднеквадратическое отклонение SDNN:", sdnn)
        print("Коэффициент вариации:", cv, "%")
        print("Среднеквадратическая разностная характеристика RMSSD:", rmssd)
        print("Амплитуда моды:", mode_amplitude)
        print("Мода:", mode)
        print("Вариационный размах:", variation_scope)
        print("Индекс напряжения регуляторных систем:", stress_idx)

        acf = series.count_acf()
        print("Автокорреляция, сдвиг 1:", round(float(acf[1]), 2))

        save_plots(series, acf)

        (
            hf,
            lf,
            vlf,
            ulf,
            centralization_index,
            lfhf_value,
            subcortical_activation,
        ) = series.count_spectrum()

        print("Высокочастотный диапазон:", hf)
        print("Низкочастотный диапазон:", lf)
        print("Очень низкочастотный диапазон:", vlf)
        print("Ультра низкочастотный компонент:", ulf)
        print("Индекс централизации:", centralization_index)
        print("Индекс вагосимпатического взаимодействия:", lfhf_value)
        print("Индекс активации подкорковых нервных центров:", subcortical_activation)

        hurst_index, fluctuation = series.count_nonlinear()
        print("Индекс Херста:", hurst_index)
        print("Показатель флуктуации DFA:", fluctuation)

        state = RRSeries.define_state(sdnn, stress_idx)
        print("Состояние:", state)

        return {
            "subject": series.subject,
            "mean": mean_val,
            "sdnn": sdnn,
            "rmssd": rmssd,
            "stress_index": stress_idx,
            "lf_hf": lfhf_value,
            "hurst": hurst_index,
            "state": state,
        }

    except Exception as exc:
        print(f"Ошибка обработки файла {file_path}: {exc}")
        return None


def main() -> None:
    """Запускает обработку всех файлов и сохраняет сводную таблицу."""
    matplotlib.use("Agg")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.csv"))
    results: list[dict[str, object]] = []

    for file_path in files:
        result = process_file(file_path)
        if result is not None:
            results.append(result)

    summary = pd.DataFrame(results)
    summary.to_csv(OUTPUT_DIR / "hrv_summary.csv", index=False)

    print("===== Сводка =====")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
