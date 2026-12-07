from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nolds

from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

MIN_RR_INTERVAL_MS: float = 300.0
MAX_RR_INTERVAL_MS: float = 2000.0
MAX_EXTRASISTOLE_REL_DIFF: float = 0.2

HISTOGRAM_BINS: list[float] = [float(value) for value in range(400, 1351, 50)]
HISTOGRAM_BIN_WIDTH: int = 50

MAX_ACF_LAG: int = 128

INPUT_DIR: Path = Path("hrv/data")
OUTPUT_DIR: Path = Path("output")


def load_rr_series(file_path: Path) -> np.ndarray:
    """Загружает ряд RR-интервалов из файла

    Args:
        file_path: Путь к файлу

    Returns:
        Массив RR-интервалов
    """
    try:
        raw_series = pd.read_csv(file_path, header=None)[0]
        return raw_series.to_numpy(dtype=float)

    except Exception as exc:
        raise ValueError(f"Не удалось прочитать файл {file_path}: {exc}") from exc


def filter_raw_data(
    raw_series: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Фильтрует данные по границам допустимого интервала

    Args:
        raw_series: массив RR-интервалов

    Returns:
        filtered_by_minmax, num_filtered_by_minmax -- кортеж, состоящий из данных после фильтрации в виде массива и числа удалённых
                интервалов
    """
    boundary_mask = (raw_series >= MIN_RR_INTERVAL_MS) & (raw_series <= MAX_RR_INTERVAL_MS)

    filtered_by_minmax = raw_series[boundary_mask]
    num_filtered_by_minmax = raw_series.size - filtered_by_minmax.size

    return filtered_by_minmax, num_filtered_by_minmax


def filter_by_extrasystoles(
    filtered_by_minmax: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Фильтрует данные на основе относительного изменения порога

    Args:
        filtered_by_minmax: Ряд после фильтрации по границам

    Returns:
        filtered_rr, num_removed_after_extrasystol -- кортеж, состоящий из данных после фильтрации в виде массива и числа удалённых
        интервалов
    """
    if filtered_by_minmax.size == 0:
        return np.array([], dtype=float), 0

    filtered = [filtered_by_minmax[0]]

    for current in filtered_by_minmax[1:]:
        previous = filtered[-1]

        if abs(current - previous) / previous < MAX_EXTRASISTOLE_REL_DIFF:
            filtered.append(current)

    filtered_rr = np.array(filtered, dtype=float)

    num_removed = filtered_by_minmax.size - filtered_rr.size

    return filtered_rr, num_removed


def count_stat(
    filtered_rr: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Рассчитывает статистики HRV

    Args:
        filtered_rr: ряд RR-интервалов после фильтрации

    Returns:
        Среднее, SDNN, CV, RMSSD, мода, амплитуда моды,
        вариационный размах и индекс напряжения

    Raises:
        ValueError: Если ряд содержит меньше двух интервалов
    """
    if len(filtered_rr) < 2:
        raise ValueError("Недостаточно интервалов для расчёта статистик")

    mean_val = np.mean(filtered_rr)
    sdnn = np.std(filtered_rr, ddof=1)
    cv = sdnn / mean_val * 100

    rmssd = np.sqrt(np.mean(np.diff(filtered_rr) ** 2))

    histogram, bin_edges = np.histogram(
        filtered_rr,
        bins=HISTOGRAM_BINS,
    )

    mode_bin = np.argmax(histogram)
    mode = (bin_edges[mode_bin] + bin_edges[mode_bin + 1]) / 2

    mode_amplitude = np.max(histogram) / len(filtered_rr) * 100

    nonzero_bins = np.flatnonzero(histogram)

    if len(nonzero_bins) == 0:
        variation_scope = 0.0
    else:
        variation_scope = (nonzero_bins[-1] - nonzero_bins[0] + 1) * HISTOGRAM_BIN_WIDTH

    if mode == 0 or variation_scope == 0:
        stress_idx = np.nan
    else:
        stress_idx = mode_amplitude / (2 * mode * variation_scope) * 1000000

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


def count_acf(
    filtered_rr: np.ndarray,
) -> np.ndarray:
    """Рассчитывает автокорреляционную функцию RR-ряда

    Args:
        filtered_rr: данные после фильтрации

    Returns:
        Массив значений автокорреляции
    """
    centered_rr = filtered_rr - np.mean(filtered_rr)

    denominator = np.sum(centered_rr**2)

    if denominator == 0:
        return np.full(
            min(len(filtered_rr), MAX_ACF_LAG + 1),
            np.nan,
        )

    acf = np.asarray(
        np.correlate(centered_rr, centered_rr, mode="full")[len(centered_rr) - 1 :] / denominator
    )

    return acf


def plot_histogram(
    filtered_rr: np.ndarray,
    file_name: str,
) -> None:
    """Строит гистограмму распределения RR-интервалов

    Args:
        filtered_rr: данные после фильтрации
        file_name: имя файла для сохранения графика
    """
    plt.figure(figsize=(20, 8))

    plt.hist(
        filtered_rr,
        bins=HISTOGRAM_BINS,
    )

    plt.savefig(OUTPUT_DIR / f"hrv_hist_{file_name}.png")
    plt.close()


def plot_acf(
    acf: np.ndarray,
    file_name: str,
) -> None:
    """Строит график автокорреляционной функции

    Args:
        acf: Массив значений автокорреляции
        file_name: Имя файла для сохранения графика
    """
    plt.figure(figsize=(60, 30))

    lags = np.arange(min(MAX_ACF_LAG + 1, len(acf)))

    plt.stem(lags, acf[: len(lags)])

    plt.savefig(OUTPUT_DIR / f"hrv_acf_{file_name}.png")
    plt.close()


def plot_scatter(
    filtered_rr: np.ndarray,
    file_name: str,
) -> None:
    """Строит скаттер плот RR-интервалов

    Args:
        filtered_rr: данные после фильтрации
        file_name: Имя файла для сохранения графика
    """
    x_data = filtered_rr[:-1]
    y_data = filtered_rr[1:]

    plt.figure(figsize=(20, 8))

    plt.xlim(400, 1300)
    plt.ylim(400, 1300)

    plt.scatter(x_data, y_data)

    plt.plot(
        [400, 1300],
        [400, 1300],
    )

    ax = plt.gca()

    center: tuple[float, float] = (975.0, 975.0)

    ellipse = Ellipse(
        xy=center,
        width=300,
        height=110,
        edgecolor="r",
        fc="None",
        ls="solid",
        lw=3,
        angle=45,
    )

    ax.add_patch(ellipse)

    plt.savefig(OUTPUT_DIR / f"hrv_scatter_{file_name}.png")
    plt.close()


def plot_rhythmogram(
    filtered_rr: np.ndarray,
    file_name: str,
) -> None:
    """Строит кардиоритмограмму

    Args:
        filtered_rr: данные после фильтрации
        file_name: имя файла для сохранения графика
    """

    timestamps = np.cumsum(np.insert(filtered_rr[:-1], 0, 0)) / 1000

    plt.figure(figsize=(20, 8))

    plt.scatter(timestamps, filtered_rr)
    plt.plot(timestamps, filtered_rr)

    plt.title("Кардиоритмограмма")

    plt.savefig(OUTPUT_DIR / f"hrv_rhythmogram_{file_name}.png")
    plt.close()


def plot_pulsogram(
    filtered_rr: np.ndarray,
    file_name: str,
) -> None:
    """Строит пульсограмму

    Args:
        filtered_rr: данные после фильтрации
        file_name: имя файла для сохранения графика

    Raises:
        ValueError: Если недостаточно точек
    """

    timestamps = np.cumsum(np.insert(filtered_rr[:-1], 0, 0)) / 1000

    if len(filtered_rr) < 3:
        return

    spline = CubicSpline(timestamps, filtered_rr)

    new_timestamps = np.arange(
        0,
        timestamps[-1],
        3,
    )

    new_values = spline(new_timestamps)

    plt.figure(figsize=(20, 8))

    plt.plot(new_timestamps, new_values)
    plt.scatter(new_timestamps, new_values)

    plt.title("Пульсограмма")

    plt.savefig(OUTPUT_DIR / f"hrv_pulsogram_{file_name}.png")
    plt.close()


def count_spectrum(
    filtered_rr: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Рассчитывает спектральные характеристики RR-ряда

    Args:
        filtered_rr: данные после фильтрации

    Returns:
        Доли HF, LF, VLF, ULF, общий спектральный индекс,
        LF/HF и индекс централизации
    """

    fft_data = np.fft.fft((filtered_rr - np.mean(filtered_rr)) / np.max(filtered_rr))

    frequencies = np.fft.fftfreq(len(filtered_rr))

    power = np.abs(fft_data) ** 2

    hf = np.sum(power[(frequencies >= 0.15) & (frequencies < 0.4)])

    lf = np.sum(power[(frequencies >= 0.04) & (frequencies < 0.15)])

    vlf = np.sum(power[(frequencies >= 0.015) & (frequencies < 0.04)])

    ulf = np.sum(power[(frequencies >= 0) & (frequencies <= 0.015)])

    total = hf + lf + vlf + ulf

    if total == 0:
        return (np.nan,) * 7

    hf_ratio = hf / total
    lf_ratio = lf / total
    vlf_ratio = vlf / total
    ulf_ratio = ulf / total

    centralization_index = (vlf + lf) / hf if hf != 0 else np.nan

    lfhf = lf / hf if hf != 0 else np.nan

    subcortical_activation = lf / vlf if vlf != 0 else np.nan

    return (
        round(hf_ratio, 2),
        round(lf_ratio, 2),
        round(vlf_ratio, 2),
        round(ulf_ratio, 2),
        round(centralization_index, 2),
        round(lfhf, 2),
        round(subcortical_activation, 2),
    )


def plot_spectrum(
    filtered_rr: np.ndarray,
    file_name: str,
) -> None:
    """Строит спектр мощности RR-ряда

    Args:
        filtered_rr: данные после фильтрации
        file_name: имя файла для сохранения графика
    """

    fft_data = np.fft.fft((filtered_rr - np.mean(filtered_rr)) / np.max(filtered_rr))

    frequencies = np.fft.fftfreq(len(filtered_rr))

    half_length = len(filtered_rr) // 2

    frequencies = frequencies[:half_length]
    power = 2 * np.abs(fft_data[:half_length] ** 2)

    plt.figure(figsize=(20, 8))

    plt.plot(frequencies, power)

    plt.savefig(OUTPUT_DIR / f"hrv_spectrum_{file_name}.png")
    plt.close()


def count_nonlinear(
    filtered_rr: np.ndarray,
) -> tuple[float, float]:
    """Рассчитывает нелинейные характеристики RR-ряда

    Args:
        filtered_rr: данные после фильтрации

    Returns:
        Индекс Херста и показатель DFA
    """

    hurst_index = nolds.hurst_rs(filtered_rr)
    fluctuation = nolds.dfa(filtered_rr)

    return (
        round(float(hurst_index), 2),
        round(float(fluctuation), 2),
    )


def define_state(
    sdnn: float,
    stress_idx: float,
) -> str:
    """Определяет состояние по SDNN и индексу напряжения

    Args:
        sdnn: Среднеквадратическое отклонение RR-интервалов
        stress_idx: Индекс напряжения регуляторных систем

    Returns:
        Текстовая характеристика состояния
    """
    if sdnn < 70:
        state = "сниженная вариабельность"
    elif sdnn < 100:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"

    if stress_idx > 35:
        state += ", напряжение"
    elif stress_idx < 30:
        state += ", расслабление"

    return state


def process_file(
    file_path: Path,
) -> dict[str, object] | None:
    """Обрабатывает один файл с RR-интервалами

    Args:
        file_path: Путь к исходному файлу

    Returns:
        Словарь с рассчитанными показателями или None,
        если обработка файла невозможна
    """
    file_name = file_path.stem

    print("=====", file_path, "=====")

    try:
        raw_series = load_rr_series(file_path)

        print("Прочитано интервалов:", raw_series.size)

        filtered_by_minmax, removed_minmax = filter_raw_data(raw_series)

        print("Удалено выбросов:", removed_minmax)

        filtered_rr, removed_extrasystoles = filter_by_extrasystoles(filtered_by_minmax)

        print("Удалено экстрасистол:", removed_extrasystoles)

        if len(filtered_rr) < 2:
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
        ) = count_stat(filtered_rr)

        print("Среднее значение:", mean_val)
        print("Среднеквадратическое отклонение SDNN:", sdnn)
        print("Коэффициент вариации:", cv, "%")
        print("Среднеквадратическая разностная характеристика RMSSD:", rmssd)
        print("Амплитуда моды:", mode_amplitude)
        print("Мода:", mode)
        print("Вариационный размах:", variation_scope)
        print("Индекс напряжения регуляторных систем:", stress_idx)

        acf = count_acf(filtered_rr)

        print(
            "Автокорреляция, сдвиг 1:",
            round(float(acf[1]), 2),
        )

        plot_histogram(filtered_rr, file_name)
        plot_acf(acf, file_name)
        plot_scatter(filtered_rr, file_name)
        plot_rhythmogram(filtered_rr, file_name)
        plot_pulsogram(filtered_rr, file_name)
        plot_spectrum(filtered_rr, file_name)

        (
            hf,
            lf,
            vlf,
            ulf,
            centralization_index,
            lfhf_value,
            subcortical_activation,
        ) = count_spectrum(filtered_rr)

        print("Высокочастотный диапазон:", hf)
        print("Низкочастотный диапазон:", lf)
        print("Очень низкочастотный диапазон:", vlf)
        print("Ультра низкочастотный компонент:", ulf)
        print("Индекс централизации:", centralization_index)
        print("Индекс вагосимпатического взаимодействия:", lfhf_value)
        print("Индекс активации подкорковых нервных центров:", subcortical_activation)

        hurst_index, fluctuation = count_nonlinear(filtered_rr)

        print("Индекс Херста:", hurst_index)
        print("Показатель флуктуации DFA:", fluctuation)

        state = define_state(sdnn, stress_idx)

        print("Состояние:", state)

        return {
            "subject": file_name,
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
    """Запускает обработку всех файлов и сохраняет сводную таблицу"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.csv"))

    results = []

    for file_path in files:
        result = process_file(file_path)

        if result is not None:
            results.append(result)

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT_DIR / "hrv_summary.csv",
        index=False,
    )

    print("===== Сводка =====")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
