"""问题二：对3 h烘房温度和水分浓度进行分段拟合。

输入：../数据/附件1_原始数据.xlsx
输出：../数据/问题二_烘房条件拟合结果.xlsx
      ../数据/问题二_温度拟合图.png
      ../数据/问题二_水分浓度拟合图.png

依赖：numpy、pandas、scipy、matplotlib、openpyxl。
运行：python 问题二_烘房条件拟合.py
保持t的单位为秒，计算时令x=t/3600。临界点判定采用连续五个点的
接近率均小于0.5%，稳定值分别取50 °C和0.05 kg/kg。
接近率为abs(y_i-y_inf)/abs(y_inf)，以原始60 s采样点判定。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "数据"
INPUT_PATH = DATA_DIR / "附件1_原始数据.xlsx"
OUTPUT_PATH = DATA_DIR / "问题二_烘房条件拟合结果.xlsx"

STABLE_VALUES = {"温度": 50.0, "水分浓度": 0.05}
THRESHOLD = 0.005
WINDOW = 5
T_END = 10800
MAX_EVAL = 100000


def linear(x, a, b):
    return a * x + b


def quadratic(x, a, b, c):
    return a * x**2 + b * x + c


def cubic(x, a, b, c, d):
    return a * x**3 + b * x**2 + c * x + d


def exponential(x, a, b, c):
    return a - b * np.exp(-c * x)


def logarithmic(x, a, b, c):
    return a + b * np.log1p(c * x)


MODELS = {
    "一次函数": (linear, 2),
    "二次函数": (quadratic, 3),
    "三次函数": (cubic, 4),
    "指数型函数": (exponential, 3),
    "对数型函数": (logarithmic, 3),
}


def find_critical_index(values, stable_value):
    """寻找连续五个接近率严格小于0.5%的第一个原始观测点。"""
    values = np.asarray(values, dtype=float)
    if stable_value == 0 or not np.isfinite(values).all():
        raise ValueError("稳定值不能为零，观测数据必须为有限数值。")
    rate = np.abs(values - stable_value) / abs(stable_value)
    for i in range(values.size - WINDOW + 1):
        if np.all(rate[i : i + WINDOW] < THRESHOLD):
            return i, rate
    raise ValueError("未找到满足连续五个点接近率小于0.5%的临界点。")


def initial_guess(model_name, x, y, stable_value):
    if model_name == "指数型函数":
        return [stable_value, max(stable_value - y[0], 1e-6), 1.0]
    if model_name == "对数型函数":
        return [y[0], max(stable_value - y[0], 1e-6), 1.0]
    return None


def fit_one_model(model_name, x, y, stable_value):
    func, parameter_count = MODELS[model_name]
    guess = initial_guess(model_name, x, y, stable_value)
    if model_name == "指数型函数":
        params, _ = curve_fit(
            func, x, y, p0=guess,
            bounds=([-np.inf, 0.0, 1e-8], [np.inf, np.inf, 100.0]),
            maxfev=MAX_EVAL, ftol=1e-12, xtol=1e-12, gtol=1e-12,
        )
    elif model_name == "对数型函数":
        params, _ = curve_fit(
            func, x, y, p0=guess,
            bounds=([-np.inf, -np.inf, 1e-8], [np.inf, np.inf, 100.0]),
            maxfev=MAX_EVAL, ftol=1e-12, xtol=1e-12, gtol=1e-12,
        )
    else:
        # numpy.polyfit按最高次幂到常数项返回，正好与下列函数参数顺序一致。
        params = np.polyfit(x, y, parameter_count - 1)
    prediction = func(x, *params)
    residual = y - prediction
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst
    rmse = float(np.sqrt(np.mean(residual**2)))
    return func, np.asarray(params, dtype=float), prediction, r2, rmse


def equation_text(model_name, params):
    # 很小的系数使用科学计数法，尾数保留四位小数，避免被写成零。
    def number(value):
        return f"{value:.4e}" if 0 < abs(value) < .01 else f"{value:.4f}"
    p = [number(v) for v in params]
    def signed(value):
        return ("+" if value >= 0 else "-") + number(abs(value))
    if model_name == "一次函数":
        return f"y={p[0]}x{signed(params[1])}"
    if model_name == "二次函数":
        return f"y={p[0]}x^2{signed(params[1])}x{signed(params[2])}"
    if model_name == "三次函数":
        return f"y={p[0]}x^3{signed(params[1])}x^2{signed(params[2])}x{signed(params[3])}"
    if model_name == "指数型函数":
        return f"y={p[0]}-{p[1]}exp(-{p[2]}x)"
    return f"y={p[0]}+{p[1]}ln(1+{p[2]}x)"


def style_sheet(ws):
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"
    edge = Side(style="thin", color="000000")
    for row in ws.iter_rows():
        for cell in row:
            cell.fill = PatternFill("solid", fgColor="FFFFFF")
            cell.font = Font(name="宋体", size=10, bold=cell.row == 1, color="000000")
            cell.border = Border(left=edge, right=edge, top=edge, bottom=edge)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if isinstance(cell.value, float):
                cell.number_format = "0.00000000"
    for col in range(1, ws.max_column + 1):
        header = str(ws.cell(1, col).value)
        width = 20
        if header in ["表达式", "拟合方程（x=t/3600）", "参数"]:
            width = 60
        elif "接近率" in header or header == "判定规则":
            width = 32
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.row_dimensions[1].height = 32
    for row in range(2, ws.max_row + 1):
        ws.row_dimensions[row].height = 38 if ws.max_row < 20 else 26


def main():
    raw = pd.read_excel(INPUT_PATH, sheet_name="Sheet1")
    raw = raw.loc[raw["时间"].between(0, T_END), ["时间", "温度", "水分浓度"]].copy()
    raw = raw.sort_values("时间").reset_index(drop=True)
    if raw.isna().any().any() or raw["时间"].duplicated().any():
        raise ValueError("附件一数据存在缺失值或重复时间点。")
    if not np.array_equal(raw["时间"].to_numpy(), np.arange(0, T_END + 1, 60)):
        raise ValueError("0~3 h数据必须包含完整的60 s采样点。")

    fit_rows = []
    critical_rows = []
    segment_rows = []
    plot_data = {}
    parameter_rows = []
    residual_rows = []
    audit_rows = []

    for variable in ["温度", "水分浓度"]:
        t_sec = raw["时间"].to_numpy(dtype=float)
        y_all = raw[variable].to_numpy(dtype=float)
        stable = STABLE_VALUES[variable]
        critical_index, rate = find_critical_index(y_all, stable)
        critical_sec = int(t_sec[critical_index])
        critical_hour = critical_sec / 3600.0
        x = t_sec[: critical_index + 1] / 3600.0
        y = y_all[: critical_index + 1]
        critical_rows.append({
            "变量": variable,
            "稳定值": stable,
            "临界时间/s": critical_sec,
            "临界时间/h": critical_hour,
            "判定规则": "连续5个原始观测点接近率均严格小于0.5%",
            "临界点起连续5个接近率": "; ".join(f"{v * 100:.4f}%" for v in rate[critical_index : critical_index + WINDOW]),
            "临界点观测值": y_all[critical_index],
            "临界点接近率": rate[critical_index],
            "五点末点时间/s": int(t_sec[critical_index + WINDOW - 1]),
            "前一观测点接近率": rate[critical_index - 1] if critical_index > 0 else np.nan,
        })
        segment_rows.extend([
            {"变量": variable, "阶段": "预热平衡阶段", "起始时间/s": 0, "结束时间/s": critical_sec, "表达式": "采用候选函数中R²最大的模型", "切换处拟合值": np.nan, "稳定值": stable, "切换跳变量": "不适用", "区间（t单位s）": f"0≤t≤{critical_sec}"},
            {"变量": variable, "阶段": "稳定阶段常数近似", "起始时间/s": critical_sec, "结束时间/s": T_END, "表达式": f"y={stable:.4f}", "切换处拟合值": np.nan, "稳定值": stable, "切换跳变量": np.nan, "区间（t单位s）": f"{critical_sec}<t≤{T_END}"},
        ])

        selected = None
        for model_name in MODELS:
            func, params, pred, r2, rmse = fit_one_model(model_name, x, y, stable)
            row = {
                "变量": variable,
                "阶段": "预热平衡阶段",
                "模型": model_name,
                "参数": "; ".join(f"{v:.10f}" for v in params),
                "拟合方程（x=t/3600）": equation_text(model_name, params),
                "R^2": r2,
                "RMSE": rmse,
                "是否最优": "否",
            }
            fit_rows.append(row)
            for letter, value in zip("abcd", params):
                parameter_rows.append({"变量": variable, "模型": model_name, "参数": letter, "参数值": float(value)})
            for ti, yi, fi in zip(t_sec[:critical_index + 1], y, pred):
                residual_rows.append({"变量": variable, "模型": model_name, "时间/s": int(ti), "原始值": yi, "拟合值": fi, "残差（原始值减拟合值）": yi - fi})
            if selected is None or (r2, -rmse) > (selected["R^2"], -selected["RMSE"]):
                selected = {"模型": model_name, "函数": func, "参数": params, "预测": pred, "R^2": r2, "RMSE": rmse}

        for row in fit_rows:
            if row["变量"] == variable and row["模型"] == selected["模型"]:
                row["是否最优"] = "是"
                segment_rows[-2]["表达式"] = equation_text(selected["模型"], selected["参数"])
        switch_value = float(selected["函数"](np.array([critical_hour]), *selected["参数"])[0])
        segment_rows[-2]["切换处拟合值"] = switch_value
        segment_rows[-1]["切换处拟合值"] = switch_value
        segment_rows[-1]["切换跳变量"] = stable - switch_value

        full_pred = np.full(len(t_sec), stable)
        full_pred[:critical_index + 1] = selected["预测"]
        full_error = y_all - full_pred
        audit_rows.append({"变量": variable, "拟合段样本数": len(y), "全时段样本数": len(y_all),
                           "拟合初值": float(selected["预测"][0]), "原始初值": float(y_all[0]),
                           "分段曲线全时段R^2": 1 - np.sum(full_error**2) / np.sum((y_all-y_all.mean())**2),
                           "分段曲线全时段RMSE": float(np.sqrt(np.mean(full_error**2))),
                           "切换跳变量": stable-switch_value,
                           "切换跳变占稳定值比例": abs(stable-switch_value)/abs(stable),
                           "临界点后接近率不小于阈值的点数": int(np.sum(rate[critical_index+1:] >= THRESHOLD)),
                           "温度单位或浓度单位": "°C" if variable == "温度" else "kg/kg"})

        plot_data[variable] = {
            "t_sec": t_sec,
            "y_all": y_all,
            "critical_sec": critical_sec,
            "x_fit": x,
            "y_fit": selected["预测"],
            "model": selected["模型"],
            "params": selected["参数"],
            "rate": rate,
            "critical_index": critical_index,
        }

    fit_df = pd.DataFrame(fit_rows)
    critical_df = pd.DataFrame(critical_rows)
    segment_df = pd.DataFrame(segment_rows)
    rate_df = pd.DataFrame({"时间/s": raw["时间"]})
    for variable in ["温度", "水分浓度"]:
        rate_df[f"{variable}接近率"] = plot_data[variable]["rate"]
    rate_df["判定阈值"] = THRESHOLD
    fit_time_sec = np.arange(0, T_END + 1, dtype=int)
    boundary_df = pd.DataFrame({"时间/s": fit_time_sec, "时间/h": fit_time_sec / 3600.0})
    for variable in ["温度", "水分浓度"]:
        selected_row = fit_df.loc[(fit_df["变量"] == variable) & (fit_df["是否最优"] == "是")].iloc[0]
        params = plot_data[variable]["params"]
        func = MODELS[selected_row["模型"]][0]
        critical_sec = int(critical_df.loc[critical_df["变量"] == variable, "临界时间/s"].iloc[0])
        prediction = np.full(fit_time_sec.shape, STABLE_VALUES[variable], dtype=float)
        mask = fit_time_sec <= critical_sec
        prediction[mask] = func(fit_time_sec[mask] / 3600.0, *params)
        boundary_df[f"{variable}边界值"] = prediction
        boundary_df[f"{variable}阶段"] = np.where(fit_time_sec <= critical_sec, "预热平衡阶段", "常数段近似")
    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        critical_df.to_excel(writer, sheet_name="临界点判定", index=False)
        fit_df.to_excel(writer, sheet_name="候选模型比较", index=False)
        segment_df.to_excel(writer, sheet_name="分段拟合结果", index=False)
        rate_df.to_excel(writer, sheet_name="接近率", index=False)
        boundary_df.to_excel(writer, sheet_name="拟合边界逐秒", index=False)
        pd.DataFrame(parameter_rows).to_excel(writer, sheet_name="完整精度参数", index=False)
        pd.DataFrame(residual_rows).to_excel(writer, sheet_name="样本拟合及残差", index=False)
        pd.DataFrame(audit_rows).to_excel(writer, sheet_name="分段曲线检查", index=False)
        raw.to_excel(writer, sheet_name="3小时原始数据", index=False)
        for ws in writer.book.worksheets:
            style_sheet(ws)
        for column in ["B", "C", "D"]:
            for cell in writer.book["接近率"][column][1:]:
                cell.number_format = "0.0000%"
        for column in ["H", "J"]:
            for cell in writer.book["临界点判定"][column][1:]:
                cell.number_format = "0.0000%"
        for cell in writer.book["分段曲线检查"]["I"][1:]:
            cell.number_format = "0.0000%"
        for cell in writer.book["完整精度参数"]["D"][1:]:
            cell.number_format = "0.000000000000E+00"
        for column in ["C", "E"]:
            for cell in writer.book["拟合边界逐秒"][column][1:]:
                cell.number_format = "0.0000"

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for variable, info in plot_data.items():
        # 拟合前原始观测散点图：仅显示附件一数据，便于观察数据分布。
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.scatter(info["t_sec"] / 3600, info["y_all"], s=22,
                   color="#FFC000", edgecolors="#9C6500", linewidths=.35,
                   label="附件一原始数据")
        ax.set_xlabel("时间/h")
        ax.set_ylabel("烘房温度/°C" if variable == "温度" else "烘房水分浓度/(kg/kg)")
        ax.set_xlim(0, 3)
        ax.grid(True, color="#D9E2F3", linewidth=.6, alpha=.7)
        ax.tick_params(direction="in")
        ax.legend(frameon=True, fancybox=False, framealpha=1,
                  edgecolor="black", facecolor="white", fontsize=9)
        fig.tight_layout()
        fig.savefig(DATA_DIR / f"问题二_{variable}拟合前散点图.png", dpi=300, facecolor="white")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.scatter(info["t_sec"] / 3600, info["y_all"], s=18, color="#FFC000", edgecolors="#9C6500", linewidths=.35, label="附件一数据")
        dense_t = np.linspace(0, info["critical_sec"], 1000)
        dense_y = MODELS[info["model"]][0](dense_t / 3600, *info["params"])
        ax.plot(dense_t / 3600, dense_y, color="#4472C4", linewidth=2.0, label=f"预热段{info['model']}拟合")
        stable = STABLE_VALUES[variable]
        ax.plot([info["critical_sec"] / 3600, 3], [stable, stable], color="#4472C4", linewidth=1.6, linestyle="--", label="常数段近似")
        ax.axvline(info["critical_sec"] / 3600, color="#A5A5A5", linewidth=1.0, linestyle=":")
        ax.set_xlabel("时间/h")
        ax.set_ylabel("烘房温度/°C" if variable == "温度" else "烘房水分浓度/(kg/kg)")
        ax.grid(True, color="#D9E2F3", linewidth=.6, alpha=.7)
        ax.tick_params(direction="in")
        ax.legend(frameon=True, fancybox=False, framealpha=1, edgecolor="black", facecolor="white", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(DATA_DIR / f"问题二_{variable}拟合图.png", dpi=300, facecolor="white")
        plt.close(fig)

        # 接近率按百分数绘制；局部放大使阈值附近的五点清晰可读。
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.plot(info["t_sec"] / 3600, info["rate"] * 100,
                color="#4472C4", linewidth=1.1, label="接近率")
        i = info["critical_index"]
        ax.scatter(info["t_sec"][i:i+WINDOW] / 3600, info["rate"][i:i+WINDOW] * 100,
                   color="#FFC000", edgecolors="#9C6500", linewidths=.35, s=35,
                   zorder=3, label="首组连续五点")
        ax.axhline(THRESHOLD * 100, color="black", linestyle="--", linewidth=1, label="0.5%阈值")
        ax.axvline(info["critical_sec"] / 3600, color="#888888", linestyle=":", linewidth=1)
        ax.set_xlabel("时间/h")
        ax.set_ylabel("接近率/%")
        ax.grid(True, color="#E5E5E5", linewidth=.5)
        ax.tick_params(direction="in")
        ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="black", facecolor="white", fontsize=8.5)
        inset = ax.inset_axes([.52, .36, .44, .57])
        lo, hi = max(0, i - 3), min(len(info["t_sec"]), i + WINDOW + 3)
        inset.plot(info["t_sec"][lo:hi], info["rate"][lo:hi] * 100,
                   color="#4472C4", linewidth=1.1)
        inset.scatter(info["t_sec"][i:i+WINDOW], info["rate"][i:i+WINDOW] * 100,
                      color="#FFC000", edgecolors="#9C6500", linewidths=.35, s=30, zorder=3)
        inset.axhline(THRESHOLD * 100, color="black", linestyle="--", linewidth=.8)
        inset.axvline(info["critical_sec"], color="#888888", linestyle=":", linewidth=.8)
        inset.set_ylim(0, max(THRESHOLD * 100 * 1.4, float(np.max(info["rate"][lo:hi])) * 110))
        inset.set_xlabel("时间/s", fontsize=8)
        inset.ticklabel_format(axis="x", style="plain", useOffset=False)
        inset.set_ylabel("接近率/%", fontsize=8)
        inset.tick_params(direction="in", labelsize=7)
        inset.grid(True, color="#E5E5E5", linewidth=.4)
        fig.tight_layout()
        fig.savefig(DATA_DIR / f"问题二_{variable}接近率图.png", dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
