from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[1]
files = list((base / "数据").glob("result3*.xlsx"))
if not files:
    raise FileNotFoundError("数据目录中未找到 result3 文件")
src = sorted(files, key=lambda p: p.stat().st_mtime)[-1]
df = pd.read_excel(src)
time = df.iloc[:, 0].to_numpy(float)
distance = df.columns[1:].astype(float).to_numpy()
concentration = df.iloc[:, 1:].to_numpy(float)
X, Y = np.meshgrid(distance, time)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
fig = plt.figure(figsize=(10, 7.2))
ax = fig.add_subplot(111, projection="3d")
surface = ax.plot_surface(X, Y, concentration, cmap="YlGnBu", linewidth=0,
                          antialiased=True, rcount=90, ccount=21,
                          shade=True)
surface = ax.plot_surface(X, Y, concentration, cmap="YlGnBu",
                          edgecolor=(0.55, 0.55, 0.55, 0.35), linewidth=0.18,
                          antialiased=True, rcount=60, ccount=21, shade=True)
ax.set_xlabel("到药材中心距离 r/cm", labelpad=10)
ax.set_ylabel("时间 t/s", labelpad=12)
ax.set_zlabel("水分浓度", labelpad=10, rotation=90)
ax.view_init(elev=30, azim=48)
ax.set_box_aspect((1.35, 2.0, 1.05))
ax.grid(True)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis._axinfo["grid"]["color"] = (0.65, 0.65, 0.65, 0.55)
    axis._axinfo["grid"]["linewidth"] = 0.55
    axis._axinfo["grid"]["linestyle"] = "-"
ax.tick_params(axis="both", pad=2, labelsize=9)
ax.tick_params(axis="z", pad=3, labelsize=9)
ax.set_zlim(0, max(0.16, float(concentration.max()) * 1.03))
cb = fig.colorbar(surface, ax=ax, shrink=0.68, pad=0.13, aspect=22)
cb.set_label("水分浓度", rotation=270, labelpad=14)
cb.ax.tick_params(labelsize=9)
fig.subplots_adjust(left=0.02, right=0.88, bottom=0.08, top=0.98)
out = base / "数据" / "第3问_位置时间水分浓度三维图.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
plt.close(fig)
