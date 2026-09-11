"""第一问 h、β 和 D 的单因素扰动灵敏度分析。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

data_dir = Path(__file__).resolve().parent.parent / "数据"
boundary = pd.read_excel(data_dir / "附件一线性插值.xlsx", sheet_name="线性插值")
bt = boundary.iloc[:, 0].to_numpy(float)
baT = boundary.iloc[:, 1].to_numpy(float)
baC = boundary.iloc[:, 2].to_numpy(float)
R, rho, cp, k = 0.02, 820., 2600., 0.36
h0, beta0, D0 = 25., 8e-7, 7e-9
C0, T0, t_end, dt, dr = 2.55, 28., 1800., 1., 0.001
tol, max_iter, relax = 1e-11, 60, 0.6
perturbations = np.array([-0.20, -0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20])

def thomas(lo, di, up, rhs):
    b, d, c = di.copy(), rhs.copy(), up.copy()
    for i in range(1, len(b)):
        q = lo[i] / b[i - 1]; b[i] -= q * c[i - 1]; d[i] -= q * d[i - 1]
    x = np.empty(len(b)); x[-1] = d[-1] / b[-1]
    for i in range(len(b) - 2, -1, -1): x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x

def tri_product(lo, di, up, y):
    z = di * y; z[1:] += lo[1:] * y[:-1]; z[:-1] += up[:-1] * y[1:]; return z

def geometry(step):
    r = np.arange(0, R + step / 2, step); rm = np.maximum(r - step / 2, 0); rp = np.minimum(r + step / 2, R)
    return r, np.pi * (rp**2 - rm**2), 2 * np.pi * rm, 2 * np.pi * rp

def op(face, V, Am, Ap, step, boundary_coef=0):
    lo = np.zeros(len(V)); up = np.zeros(len(V)); lo[1:] = face * Am[1:] / step / V[1:]; up[:-1] = face * Ap[:-1] / step / V[:-1]
    di = -(lo + up); di[-1] -= boundary_coef * 2 * np.pi * R / V[-1]; return lo, di, up

def simulate(h=h0, beta=beta0, D=D0):
    time = np.arange(0, t_end + dt / 2, dt); r, V, Am, Ap = geometry(dr); n = len(r)
    T = np.full(n, T0); C = np.full(n, C0); T_hist = np.empty((len(time), n)); C_hist = np.empty_like(T_hist); T_hist[0] = T; C_hist[0] = C
    lo, di, up = op(np.full(n - 1, k / (rho * cp)), V, Am, Ap, dr, h / (rho * cp))
    ml, md, mu = -dt * lo / 2, 1 - dt * di / 2, -dt * up / 2
    for j in range(len(time) - 1):
        t0, t1 = time[j:j + 2]
        rhs = tri_product(dt * lo / 2, 1 + dt * di / 2, dt * up / 2, T)
        rhs[-1] += dt / 2 * h / (rho * cp) * 2 * np.pi * R / V[-1] * (np.interp(t0, bt, baT) + np.interp(t1, bt, baT))
        T = thomas(ml, md, mu, rhs)
        old = C.copy(); rhs = None
        Dfun = lambda z: D * np.exp(-0.89 / z)
        d_old = Dfun(old); flo, fdi, fup = op((d_old[:-1] + d_old[1:]) / 2, V, Am, Ap, dr, beta)
        rhs = tri_product(dt * flo / 2, 1 + dt * fdi / 2, dt * fup / 2, old)
        rhs[-1] += dt / 2 * beta * 2 * np.pi * R / V[-1] * (np.interp(t0, bt, baC) + np.interp(t1, bt, baC))
        new = old.copy()
        for _ in range(max_iter):
            d_new = Dfun(new); flo, fdi, fup = op((d_new[:-1] + d_new[1:]) / 2, V, Am, Ap, dr, beta)
            candidate = thomas(-dt * flo / 2, 1 - dt * fdi / 2, -dt * fup / 2, rhs)
            err = np.max(np.abs(candidate - new))
            if err < tol: break
            new = relax * candidate + (1 - relax) * new
        C = candidate; T_hist[j + 1] = T; C_hist[j + 1] = C
    return time, r, T_hist, C_hist

def style(ws):
    ws.sheet_view.showGridLines = False; edge = Side(style="thin", color="000000")
    for row in ws.iter_rows():
        for c in row:
            c.fill = PatternFill("solid", fgColor="FFFFFF"); c.font = Font(name="宋体", size=10, bold=c.row == 1, color="000000")
            c.border = Border(left=edge, right=edge, top=edge, bottom=edge); c.alignment = Alignment(horizontal="center", vertical="center")
            if isinstance(c.value, float): c.number_format = "0.000000"

cases = {"h": (h0, "h/(W·m^-2·K^-1)", "传热系数 h"), "β": (beta0, "β/(m·s^-1)", "传质系数 β"), "D": (D0, "D/(m²·s^-1)", "扩散系数 D")}
base_time, base_r, base_T, base_C = simulate()
base_avg_C = np.sum(base_C[-1] * geometry(dr)[1]) / np.sum(geometry(dr)[1])
records = []; curves_h = {}; curves_beta = {}
for key, (base_x, _, _) in cases.items():
    for p in perturbations:
        kwargs = {"h": h0, "beta": beta0, "D": D0}; kwargs["h" if key == "h" else "beta" if key == "β" else "D"] = base_x * (1 + p)
        time, r, T_hist, C_hist = simulate(**kwargs)
        avg_C = np.sum(C_hist[-1] * geometry(dr)[1]) / np.sum(geometry(dr)[1])
        outputs = {"中心温度/°C": T_hist[-1, 0], "表面水分浓度/(kg/kg)": C_hist[-1, -1], "平均水分浓度/(kg/kg)": avg_C}
        for metric, value in outputs.items():
            base_y = {"中心温度/°C": base_T[-1, 0], "表面水分浓度/(kg/kg)": base_C[-1, -1], "平均水分浓度/(kg/kg)": base_avg_C}[metric]
            si = np.nan if p == 0 else ((value - base_y) / base_y) / p
            records.append([key, base_x * (1 + p), p, metric, value, value - base_y, (value - base_y) / base_y, si])
        if key == "h": curves_h[p] = T_hist[:, 0]
        if key == "β": curves_beta[p] = C_hist[:, -1]
result = pd.DataFrame(records, columns=["参数", "扰动后参数值", "扰动比例", "输出指标", "输出值", "输出变化量", "输出变化率", "SI"])
summary = result[result["扰动比例"] != 0].groupby(["参数", "输出指标"], as_index=False).agg(平均绝对SI=("SI", lambda x: float(np.mean(np.abs(x)))), 最大绝对SI=("SI", lambda x: float(np.max(np.abs(x)))))
with pd.ExcelWriter(data_dir / "第1问_灵敏度分析.xlsx", engine="openpyxl") as writer:
    result.to_excel(writer, index=False, sheet_name="扰动结果"); summary.to_excel(writer, index=False, sheet_name="SI汇总")
    for ws in writer.book.worksheets: style(ws)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7.5, 4.5)); cmap = plt.get_cmap("viridis")
for i, p in enumerate(perturbations): ax.plot(base_time, curves_h[p], color=cmap(i / (len(perturbations) - 1)), label=f"{p:+.0%}")
ax.set_xlabel("时间/s"); ax.set_ylabel("药材中心温度/°C"); ax.grid(True, color="#D9E2F3", linewidth=.6, alpha=.65); ax.legend(title="h扰动", frameon=True, fancybox=False, framealpha=1, edgecolor="black", facecolor="white", ncol=3, fontsize=8); fig.tight_layout(); fig.savefig(data_dir / "第1问_h扰动中心温度包络图.png", dpi=300, facecolor="white"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for i, p in enumerate(perturbations):
    ax.plot(base_time, curves_beta[p], color=cmap(i / (len(perturbations) - 1)), label=f"{p:+.0%}")
ax.set_xlabel("时间/s"); ax.set_ylabel("药材表面水分浓度/(kg/kg)")
ax.grid(True, color="#D9E2F3", linewidth=.6, alpha=.65)
ax.legend(title="β扰动", frameon=True, fancybox=False, framealpha=1,
          edgecolor="black", facecolor="white", ncol=3, fontsize=8)
fig.tight_layout()
fig.savefig(data_dir / "第1问_β扰动表面水分浓度包络图.png", dpi=300, facecolor="white")
plt.close(fig)
