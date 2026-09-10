"""附件一在 0~1800 s 内的最小二乘拟合与逐秒补值。

输入文件：../数据/附件1_原始数据.xlsx
输出文件：../数据/附件一补值_计算数据.json、../数据/附件一补值_拟合曲线.png
依赖：numpy、pandas、openpyxl（读取 Excel）、matplotlib

运行方式：在“支撑材料/代码”目录执行
python 第1问_附件一最小二乘补值.py
node 第1问_生成附件一补值表格.mjs
第二步需要 Node.js 和 @oai/artifact-tool，用于导出 附件一补值.xlsx。

说明：本程序补齐附件一的烘房环境边界数据。药材内部每隔 0.1 cm 的温度和
水分浓度需要求解传热传质方程，不能由附件一的时间序列直接拟合得到。
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 读取数据并集中设置拟合范围、阶次和输出位置
code_dir = Path(__file__).resolve().parent
input_path = code_dir.parent / "数据" / "附件1_原始数据.xlsx"
data_dir = code_dir.parent / "数据"
json_path = data_dir / "附件一补值_计算数据.json"
figure_path = data_dir / "附件一补值_拟合曲线.png"

start_time = 0
end_time = 1800
time_step = 1
degree = 2

raw = pd.read_excel(input_path)
raw = raw.loc[
    (raw["时间"] >= start_time) & (raw["时间"] <= end_time),
    ["时间", "温度", "水分浓度"],
].copy()

if raw.empty or raw["时间"].duplicated().any():
    raise ValueError("附件一在 0~1800 s 内无有效数据，或时间列存在重复值。")

# 将时间缩放到 [0, 1]，改善多项式最小二乘计算的数值稳定性
t_raw = raw["时间"].to_numpy(dtype=float)
x_raw = t_raw / end_time
t_full = np.arange(start_time, end_time + time_step, time_step, dtype=int)
x_full = t_full / end_time

temperature_coef = np.polynomial.polynomial.polyfit(
    x_raw, raw["温度"].to_numpy(dtype=float), degree
)
moisture_coef = np.polynomial.polynomial.polyfit(
    x_raw, raw["水分浓度"].to_numpy(dtype=float), degree
)
temperature_fit = np.polynomial.polynomial.polyval(x_full, temperature_coef)
moisture_fit = np.polynomial.polynomial.polyval(x_full, moisture_coef)

# 原采样时刻保留附件原值，其余时刻采用拟合值
raw_index = raw.set_index("时间")
temperature_filled = temperature_fit.copy()
moisture_filled = moisture_fit.copy()
source = np.full(t_full.size, "最小二乘补值", dtype=object)
for i, t in enumerate(t_full):
    if t in raw_index.index:
        temperature_filled[i] = float(raw_index.at[t, "温度"])
        moisture_filled[i] = float(raw_index.at[t, "水分浓度"])
        source[i] = "附件原始值"

temperature_pred_raw = np.polynomial.polynomial.polyval(x_raw, temperature_coef)
moisture_pred_raw = np.polynomial.polynomial.polyval(x_raw, moisture_coef)


def calculate_metrics(actual, predicted):
    """计算拟合优度、均方根误差和最大绝对误差。"""
    residual = actual - predicted
    ss_total = np.sum((actual - np.mean(actual)) ** 2)
    return {
        "R2": float(1 - np.sum(residual**2) / ss_total),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "最大绝对误差": float(np.max(np.abs(residual))),
    }


metrics = {
    "温度": calculate_metrics(raw["温度"].to_numpy(), temperature_pred_raw),
    "水分浓度": calculate_metrics(raw["水分浓度"].to_numpy(), moisture_pred_raw),
}

# 保存供 Excel 构建程序读取的逐秒结果和拟合参数
result = {
    "说明": {
        "拟合范围_s": [start_time, end_time],
        "时间步长_s": time_step,
        "多项式阶次": degree,
        "缩放变量": "x=t/1800",
        "温度拟合式": "T=a0+a1*x+a2*x^2",
        "水分浓度拟合式": "C=b0+b1*x+b2*x^2",
    },
    "温度系数": temperature_coef.tolist(),
    "水分浓度系数": moisture_coef.tolist(),
    "拟合指标": metrics,
    "逐秒数据": [
        {
            "时间_s": int(t_full[i]),
            "温度_补值后_C": float(temperature_filled[i]),
            "水分浓度_补值后_kg_kg": float(moisture_filled[i]),
            "数据来源": str(source[i]),
            "温度_连续拟合_C": float(temperature_fit[i]),
            "水分浓度_连续拟合_kg_kg": float(moisture_fit[i]),
        }
        for i in range(t_full.size)
    ],
}
data_dir.mkdir(parents=True, exist_ok=True)
json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

# 绘制原始散点与最小二乘拟合曲线，图内不设置标题
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].scatter(t_raw, raw["温度"], s=22, color="#D55E00", label="附件原始值", zorder=3)
axes[0].plot(t_full, temperature_fit, color="#0072B2", linewidth=1.8, label="二次最小二乘拟合")
axes[0].set_xlabel("时间/s")
axes[0].set_ylabel("烘房温度/°C")
axes[0].grid(alpha=0.25)
axes[0].legend()

axes[1].scatter(t_raw, raw["水分浓度"], s=22, color="#D55E00", label="附件原始值", zorder=3)
axes[1].plot(t_full, moisture_fit, color="#009E73", linewidth=1.8, label="二次最小二乘拟合")
axes[1].set_xlabel("时间/s")
axes[1].set_ylabel("烘房水分浓度/(kg/kg)")
axes[1].grid(alpha=0.25)
axes[1].legend()

fig.tight_layout()
fig.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close(fig)
