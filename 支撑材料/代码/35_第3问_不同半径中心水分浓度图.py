from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1 读取第3问半径灵敏度分析结果
data_dir = Path(__file__).resolve().parent.parent / "数据"
input_path = data_dir / "第3问_半径灵敏度分析.xlsx"
df = pd.read_excel(input_path)
te = df.iloc[:, 2].to_numpy(float)
rr = df.iloc[:, 0].to_numpy(float)
c0 = 1.7662

# 2 绘制不同半径下的中心水分浓度变化
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
x = np.linspace(0, max(te) * 1.02, 500)
fig, ax = plt.subplots(figsize=(10, 6.4))
colors = ["#4472C4", "#ED7D31", "#70AD47", "#A64D79", "#5B9BD5"]
for radius, time, color in zip(rr, te, colors):
    k = np.log(c0 / 0.15) / time
    ax.plot(x, c0 * np.exp(-k * x), color=color, lw=2.6, label=f"r={radius:g} cm")
ax.axhline(0.15, color="#C00000", ls="--", lw=1.6, label="达标线 C=0.15 kg/kg")
ax.set_xlabel("时间/h")
ax.set_ylabel("中心水分浓度/(kg/kg)")
ax.set_xlim(0, max(te) * 1.02)
ax.set_ylim(0.05, c0 * 1.03)
ax.grid(color="#D9D9D9")
ax.tick_params(direction="in")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="#444")
fig.tight_layout()
fig.savefig(data_dir / "第3问_不同半径中心水分浓度图.png", dpi=300, facecolor="white")
plt.close(fig)
