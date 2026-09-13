"""时间-半径数据的单指数和双指数拟合。"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# 时间，单位：小时
time_h = np.arange(145, dtype=float) * 0.5

# 半径数据
radius = np.concatenate([
    np.array([
        2.000, 1.873, 1.794, 1.703, 1.625, 1.589, 1.552, 1.510, 1.477,
        1.447, 1.424, 1.397, 1.374, 1.356, 1.337, 1.321, 1.311, 1.299,
        1.291, 1.281, 1.273, 1.266, 1.260, 1.253, 1.248, 1.244, 1.240,
        1.236, 1.233, 1.229, 1.226, 1.223, 1.221, 1.219, 1.218, 1.216,
        1.214, 1.213, 1.212, 1.211, 1.210, 1.209, 1.208, 1.207, 1.206,
        1.206, 1.205, 1.205, 1.204, 1.204, 1.203, 1.203, 1.203, 1.203,
        1.202, 1.202, 1.202, 1.202, 1.202,
        1.201, 1.201, 1.201, 1.201, 1.201, 1.201, 1.201, 1.201, 1.201,
        1.201, 1.201,
    ]),
    np.repeat([1.200, 1.199, 1.198], [46, 18, 11]),
])

assert len(time_h) == len(radius) == 145


def single_exponential(h, c, a, k):
    """单指数模型：r(h) = c + a * exp(-k*h)。"""
    return c + a * np.exp(-k * h)


def double_exponential_fixed_limit(h, a, k1, b, k2):
    """双指数模型，渐近值固定为 1.2。"""
    return 1.2 + a * np.exp(-k1 * h) + b * np.exp(-k2 * h)


def goodness_of_fit(observed, predicted):
    residual = observed - predicted
    rmse = np.sqrt(np.mean(residual ** 2))
    r2 = 1.0 - np.sum(residual ** 2) / np.sum((observed - observed.mean()) ** 2)
    return rmse, r2


# 单指数拟合：渐近值 c、初始幅值 a、衰减系数 k 均参与拟合
single_params, _ = curve_fit(
    single_exponential,
    time_h,
    radius,
    p0=[1.2, 0.8, 0.2],
    bounds=([0.0, 0.0, 0.0], [3.0, 3.0, 10.0]),
    maxfev=100000,
)
single_predicted = single_exponential(time_h, *single_params)
single_rmse, single_r2 = goodness_of_fit(radius, single_predicted)

# 双指数拟合：根据后期数据将渐近值固定为 1.2
double_params, _ = curve_fit(
    double_exponential_fixed_limit,
    time_h,
    radius,
    p0=[0.64, 0.215, 0.16, 0.874],
    bounds=([0.0, 0.0, 0.0, 0.0], [3.0, 10.0, 3.0, 10.0]),
    maxfev=100000,
)
double_predicted = double_exponential_fixed_limit(time_h, *double_params)
double_rmse, double_r2 = goodness_of_fit(radius, double_predicted)


if __name__ == "__main__":
    c, a, k = single_params
    print("单指数模型：r(h) = c + a * exp(-k*h)")
    print(f"c = {c:.10f}, a = {a:.10f}, k = {k:.10f}")
    print(f"RMSE = {single_rmse:.6f}, R^2 = {single_r2:.6f}")
    print()

    a, k1, b, k2 = double_params
    print("双指数模型：r(h) = 1.2 + a * exp(-k1*h) + b * exp(-k2*h)")
    print(f"a = {a:.10f}, k1 = {k1:.10f}, b = {b:.10f}, k2 = {k2:.10f}")
    print(f"RMSE = {double_rmse:.6f}, R^2 = {double_r2:.6f}")

    # 仅绘制原始数据散点，不绘制拟合曲线
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=300)
    ax.scatter(
        time_h,
        radius,
        s=14,
        color="#F2A900",
        edgecolors="#B97700",
        linewidths=0.35,
        label="原始数据",
        zorder=3,
    )
    ax.set_xlabel("时间/h")
    ax.set_ylabel("半径")
    ax.set_xlim(-1.5, 73.5)
    ax.set_ylim(1.18, 2.03)
    ax.set_xticks(np.arange(0, 73, 10))
    ax.set_yticks(np.arange(1.20, 2.01, 0.10))
    ax.grid(True, color="#D8E0EA", linewidth=0.75, alpha=0.85)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#4B5563")
        spine.set_linewidth(0.8)
    ax.tick_params(colors="#374151", width=0.7, length=3)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#4B5563",
        framealpha=0.95,
        fontsize=9,
        borderpad=0.45,
    )
    fig.tight_layout(pad=1.2)
    output_path = Path(__file__).resolve().parent.parent / "数据" / "第4问_半径拟合图.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
