"""绘制第一问附件一插值前的原始散点图。"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

data_dir = Path(__file__).resolve().parent.parent / "数据"
raw = pd.read_excel(data_dir / "附件1_原始数据.xlsx", sheet_name="Sheet1")
raw = raw.loc[raw["时间"].between(0, 1800)].sort_values("时间")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

plots = [
    ("温度", "温度/°C", "#E67E22", "第1问_插值前烘房温度原始散点图.png"),
    ("水分浓度", "水分浓度/(kg/kg)", "#168AAD", "第1问_插值前烘房水分浓度原始散点图.png"),
]

for column, ylabel, color, filename in plots:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(raw["时间"], raw[column], s=30, color=color, edgecolors="black",
               linewidths=0.45, alpha=0.9, label="附件一原始数据")
    ax.set_xlabel("时间/s")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1800)
    ax.grid(True, color="#D9E2F3", linewidth=0.7, alpha=0.8)
    ax.tick_params(direction="in")
    ax.legend(frameon=True, fancybox=False, framealpha=1, edgecolor="black",
              facecolor="white", fontsize=9)
    fig.tight_layout()
    fig.savefig(data_dir / filename, dpi=300, facecolor="white")
    plt.close(fig)
