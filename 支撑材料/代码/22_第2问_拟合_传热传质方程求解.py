"""第二问：按《公式》的径向传热传质模型计算0~3 h药材状态。

输入：../数据/第2问_烘房条件拟合结果.xlsx、附件3_result2模板.xlsx。
输出：../数据/result2.xlsx、第2问_表3表4与数值检查.xlsx、两张变化曲线图。
依赖：numpy、pandas、scipy、matplotlib、openpyxl。
运行：python 22_第2问_拟合_传热传质方程求解.py
先运行问题二_烘房条件拟合.py可重新生成边界参数；计算全部使用完整精度。
温度用摄氏度储存，仅计算扩散系数D时加273.15换为K。
"""

# 1 导入库
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# 2 输入数据路径
DATA_DIR = Path(__file__).resolve().parent.parent / "数据"
FIT_PATH = DATA_DIR / "第2问_烘房条件拟合结果.xlsx"
TEMPLATE_PATH = DATA_DIR / "附件3_result2模板.xlsx"

# 3 参数、初值、内部网格与误差限
R = 0.02                 # 药材半径，m；第二问不考虑收缩
h = 25.0                 # 对流换热系数，W/(m²·K)
beta = 8e-7              # 对流传质系数，m/s
T0, C0 = 28.0, 2.55      # 药材初始温度/°C、干基含水率/(kg/kg)
T_END = 10800            # 输出时长，s
TOL_T, TOL_C = 1e-10, 1e-11
MAX_ITER = 50
# 网格检查：固定时间步长加密空间；再固定空间加密时间。
GRID_CASES = [(0.5, 0.000125), (0.5, 0.0000625), (0.5, 0.00003125), (0.25, 0.00003125)]
OUTPUT_DR = 0.001        # 交付径向间隔0.1 cm
PAPER_TIMES = np.arange(1800, T_END + 1, 1800)
PAPER_COLS = np.array([0, 5, 10, 15, 20])


# 4 边界、物性与核心离散公式
def read_boundary():
    critical = pd.read_excel(FIT_PATH, sheet_name="临界点判定").set_index("变量")
    compare = pd.read_excel(FIT_PATH, sheet_name="候选模型比较")
    params = pd.read_excel(FIT_PATH, sheet_name="完整精度参数")
    boundary = {}
    for name in ["温度", "水分浓度"]:
        selected = compare.loc[(compare["变量"] == name) & (compare["是否最优"] == "是")]
        if len(selected) != 1 or selected.iloc[0]["模型"] != "三次函数":
            raise ValueError("本程序沿用已确定的三次拟合，请先核对边界模型。")
        p = params.loc[(params["变量"] == name) & (params["模型"] == "三次函数")]
        p = p.set_index("参数").loc[list("abcd"), "参数值"].to_numpy(float)
        boundary[name] = (float(critical.loc[name, "临界时间/s"]),
                          float(critical.loc[name, "稳定值"]), p)
    return boundary


def air(t, entry, right=False):
    cutoff, stable, p = entry
    # 分段点两侧取单侧极限，避免把跳变平摊成一个时间步的斜坡。
    return stable if t > cutoff or (right and t == cutoff) else float(np.polyval(p, t / 3600))


def properties(T, C):
    if np.any(C <= 0) or np.any(T <= -273.15):
        raise ValueError("物性公式要求C>0且绝对温度>0，不能截断无效解。")
    rho = 650 + 128 * C
    cp = 1450 + 2736 * C / (C + 1)
    k = 0.21 + 0.38 * C / (C + 1)
    D = 2.4e-3 * np.exp(-0.45 / C) * np.exp(-3850 / (T + 273.15))
    return rho, cp, k, D


def geometry(dr):
    n = int(round(R / dr))
    if not np.isclose(n * dr, R):
        raise ValueError("内部径向步长必须整除半径。")
    # 表面水分在最初数秒存在很薄的扩散层，末2 mm分别再加密2倍、8倍。
    # 各小区间端点保留0.1 cm输出节点，内部使用节点间实际距离。
    parts = int(round(OUTPUT_DR / dr))
    r = np.concatenate([np.linspace(j * OUTPUT_DR, (j+1) * OUTPUT_DR,
                        parts * (8 if j == 19 else 2 if j == 18 else 1) + 1)[:-1]
                        for j in range(20)] + [np.array([R])])
    n = len(r) - 1
    faces = (r[:-1] + r[1:]) / 2
    rm, rp = np.r_[0, faces], np.r_[faces, R]
    V = np.pi * (rp**2 - rm**2)  # 已消去公共长度L
    lo, up = np.zeros(n + 1), np.zeros(n + 1)
    lo[1:] = 2 * np.pi * rm[1:] / (V[1:] * np.diff(r))
    up[:-1] = 2 * np.pi * rp[:-1] / (V[:-1] * np.diff(r))
    return r, V, lo, up, 2 * np.pi * R / V[-1]


def operators(T, C, geo):
    _, _, gl, gu, surface = geo
    rho, cp, k, D = properties(T, C)
    alpha = k / (rho * cp)
    # 热方程严格沿用alpha(C)乘径向拉普拉斯，不把alpha置于空间导数内。
    tl, tu = alpha * gl, alpha * gu
    tq = h / (rho[-1] * cp[-1]) * surface
    td = -(tl + tu)
    td[-1] -= tq
    # 质方程为散度形式，D在相邻节点界面取算术平均。
    face = (D[:-1] + D[1:]) / 2
    cl, cu = gl.copy(), gu.copy()
    cl[1:] *= face
    cu[:-1] *= face
    cq = beta * surface
    cd = -(cl + cu)
    cd[-1] -= cq
    return (tl, td, tu, tq), (cl, cd, cu, cq)


def product(op, y, exterior):
    lo, di, up, q = op
    out = di * y
    out[1:] += lo[1:] * y[:-1]
    out[:-1] += up[:-1] * y[1:]
    out[-1] += q * exterior
    return out


def implicit_step(op, rhs, step, exterior):
    lo, di, up, q = op
    matrix = np.zeros((3, len(di)))
    matrix[0, 1:] = -step * up[:-1] / 2
    matrix[1] = 1 - step * di / 2
    matrix[2, :-1] = -step * lo[1:] / 2
    b = rhs.copy()
    b[-1] += step * q * exterior / 2
    return solve_banded((1, 1), matrix, b, overwrite_ab=True,
                        overwrite_b=True, check_finite=False)


# 5 Crank–Nicolson逐时间层求解及非线性耦合迭代
def solve(boundary, dt=0.5, dr=0.0005, t_end=T_END):
    geo = geometry(dr)
    r, V = geo[:2]
    if not np.isclose(round(1 / dt) * dt, 1):
        raise ValueError("时间步长必须整除1 s。")
    ratio = round(OUTPUT_DR / dr)
    if not np.isclose(ratio * dr, OUTPUT_DR):
        raise ValueError("内部径向网格必须包含输出节点。")
    output_idx = np.argmin(abs(r[:, None] - np.arange(21)[None, :] * OUTPUT_DR), axis=0)
    if not np.allclose(r[output_idx], np.arange(21)*OUTPUT_DR, atol=1e-13):
        raise ValueError("缺少要求的径向输出节点。")
    T, C = np.full(len(r), T0), np.full(len(r), C0)
    out_t, out_c = np.empty((int(t_end) + 1, 21)), np.empty((int(t_end) + 1, 21))
    out_t[0], out_c[0] = T[output_idx], C[output_idx]
    count, worst_t, worst_c, balance = 0, 0.0, 0.0, 0.0
    min_t, max_t, min_c, max_c = T0, T0, C0, C0
    content0 = float(V @ C)
    flux_integral = 0.0
    op_t, op_c = operators(T, C, geo)
    start = perf_counter()
    # 在初始时刻及分段边界跳变后的1 s内取0.001 s，随后9 s取0.01 s。
    # 这使初值与Robin边界不相容产生的短时扩散层也能被时间网格解析。
    breaks = sorted({0.0, *[v[0] for v in boundary.values() if v[0] < t_end], float(t_end)})
    time_parts = []
    for left, right in zip(breaks[:-1], breaks[1:]):
        for a, b, step in [(left, min(left+1, right), .001),
                           (min(left+1, right), min(left+10, right), .01),
                           (min(left+10, right), right, dt)]:
            if b > a:
                time_parts.append(np.linspace(a, b, int(round((b-a)/step))+1)[:-1])
    times = np.r_[np.concatenate(time_parts), t_end]
    for t0, t1 in zip(times[:-1], times[1:]):
        step = t1 - t0
        at0, ac0 = [air(t0, boundary[v], right=True) for v in ["温度", "水分浓度"]]
        at1, ac1 = [air(t1, boundary[v]) for v in ["温度", "水分浓度"]]
        rhs_t = T + step * product(op_t, T, at0) / 2
        rhs_c = C + step * product(op_c, C, ac0) / 2
        new_t, new_c = T.copy(), C.copy()
        for it in range(1, MAX_ITER + 1):
            next_t_op, next_c_op = operators(new_t, new_c, geo)
            candidate_t = implicit_step(next_t_op, rhs_t, step, at1)
            candidate_c = implicit_step(next_c_op, rhs_c, step, ac1)
            err_t = float(np.max(np.abs(candidate_t - new_t)))
            err_c = float(np.max(np.abs(candidate_c - new_c)))
            new_t, new_c = candidate_t, candidate_c
            if err_t < TOL_T and err_c < TOL_C:
                break
        else:
            raise RuntimeError(f"t={t1:g} s耦合迭代未收敛：{err_t:g}，{err_c:g}")
        count = max(count, it)
        worst_t, worst_c = max(worst_t, err_t), max(worst_c, err_c)
        flux_integral += step * beta * 2 * np.pi * R * ((C[-1]-ac0) + (new_c[-1]-ac1)) / 2
        T, C = new_t, new_c
        op_t, op_c = operators(T, C, geo)
        balance = max(balance, abs(float(V @ C) - content0 + flux_integral) / content0)
        min_t, max_t = min(min_t, float(T.min())), max(max_t, float(T.max()))
        min_c, max_c = min(min_c, float(C.min())), max(max_c, float(C.max()))
        if abs(t1 - round(t1)) < 1e-8:
            out_t[round(t1)], out_c[round(t1)] = T[output_idx], C[output_idx]
    if not np.isfinite(out_t).all() or not np.isfinite(out_c).all():
        raise RuntimeError("求解结果存在非有限值。")
    return out_t, out_c, {
        "时间步长/s": dt, "径向步长/cm": dr * 100, "径向节点数": len(r),
        "表面最小径向步长/cm": dr * 100 / 8,
        "最大迭代次数": count, "最终迭代温度差上限/°C": worst_t,
        "最终迭代水分差上限/(kg/kg)": worst_c,
        "水分方程积分平衡最大相对残差": balance,
        "内部温度最小值/°C": min_t, "内部温度最大值/°C": max_t,
        "内部水分最小值/(kg/kg)": min_c, "内部水分最大值/(kg/kg)": max_c,
        "计算用时/s": perf_counter() - start,
    }


# 6 保存表格（黑框白底，不依赖个人绝对路径）
def add_sheet(wb, name, headers, rows, wide=False):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B2"
    edge = Side(style="thin", color="000000")
    border = Border(left=edge, right=edge, top=edge, bottom=edge)
    font = Font(name="宋体", size=10, color="000000")
    bold = Font(name="宋体", size=10, bold=True, color="000000")
    fill = PatternFill("solid", fgColor="FFFFFF")
    alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i in range(1, len(headers)+1):
        ws.column_dimensions[get_column_letter(i)].width = 29 if wide else (26 if i == 1 else 12)
    ws.row_dimensions[1].height = 48 if wide else 32
    def append(values, header=False):
        cells = []
        for j, value in enumerate(values):
            if isinstance(value, np.generic):
                value = value.item()
            c = WriteOnlyCell(ws, value=value)
            c.font, c.fill, c.border, c.alignment = bold if header else font, fill, border, alignment
            if isinstance(value, float):
                c.number_format = "0.000000E+00" if wide else "0.0000"
            cells.append(c)
        ws.append(cells)
    append(headers, True)
    for row in rows:
        append(row)
    return ws


def main():
    boundary = read_boundary()
    template = load_workbook(TEMPLATE_PATH, read_only=True)
    if template.sheetnames != ["温度", "水分浓度"]:
        raise ValueError("结果模板工作表与题目要求不一致。")
    title = template["温度"].cell(1, 1).value
    template.close()
    checks, comparisons = [], []
    previous = None
    for dt, dr in GRID_CASES:
        T, C, check = solve(boundary, dt, dr)
        checks.append(check)
        if previous is not None:
            pt, pc, pdt, pdr = previous
            comparisons.append({
                "比较网格": f"({pdt:g}s,{pdr*100:g}cm) 与 ({dt:g}s,{dr*100:g}cm)",
                "全输出点温度最大差/°C": float(np.max(np.abs(T-pt))),
                "全输出点水分最大差/(kg/kg)": float(np.max(np.abs(C-pc))),
                "表3温度最大差/°C": float(np.max(np.abs((T-pt)[np.ix_(PAPER_TIMES, PAPER_COLS)]))),
                "表4水分最大差/(kg/kg)": float(np.max(np.abs((C-pc)[np.ix_(PAPER_TIMES, PAPER_COLS)]))),
            })
        previous = T, C, dt, dr
        print(f"Δt={dt:g}s，Δr={dr*100:g}cm，最大迭代{check['最大迭代次数']}次，耗时{check['计算用时/s']:.1f}s", flush=True)
    # 最细内部网格按1 s、0.1 cm直接抽样；最终表格统一保留四位小数。
    wb = Workbook(write_only=True)
    headers = [title, *np.round(np.arange(21) / 10, 1)]
    for name, values in [("温度", T), ("水分浓度", C)]:
        add_sheet(wb, name, headers, ([i, *np.round(row, 4)] for i, row in enumerate(values)))
    wb.save(DATA_DIR / "result2.xlsx")
    wb = Workbook(write_only=True)
    for name, values in [("表3_药材温度", T), ("表4_药材水分浓度", C)]:
        add_sheet(wb, name, ["时间/h（距离/cm）", 0, .5, 1, 1.5, 2],
                  ([t/3600, *np.round(values[t, PAPER_COLS], 4)] for t in PAPER_TIMES))
    for name, records in [("网格比较", comparisons), ("迭代与积分平衡", checks)]:
        add_sheet(wb, name, list(records[0]), [list(row.values()) for row in records], wide=True)
    records = [
        ["几何与初值", "R=0.02 m；T0=28 °C；C0=2.55 kg/kg"],
        ["表面对流", "h=25 W/(m²·K)；β=8×10^-7 m/s"],
        ["热方程", "T_t=k(C)/[ρ(C)cp(C)]·(T_rr+T_r/r)"],
        ["水分方程", "C_t=(1/r)∂[rD(C,T)C_r]/∂r"],
        ["密度ρ/(kg/m³)", "650+128C"], ["比热容cp/(J/(kg·K))", "1450+2736C/(C+1)"],
        ["导热系数k/(W/(m·K))", "0.21+0.38C/(C+1)"],
        ["扩散系数D/(m²/s)", "0.0024exp(-0.45/C)exp[-3850/(T+273.15)]；此处T以°C存储"],
        ["边界参数文件", FIT_PATH.name + "：完整精度参数、临界点判定"],
        ["原始数据", "附件1_原始数据.xlsx；稳定值、判据按《公式》问题二"],
        ["时间范围", "0~10800 s；临界点后烘房条件按稳定常数继续延拓"],
        ["说明", "既定热方程忽略导热系数的空间梯度项；忽略端面效应、潜热和收缩"],
        ["输入拟合偏差", "拟合初值不强制等于观测初值，切换处存在跳变，内部状态连续推进"],
    ]
    add_sheet(wb, "模型与输入", ["项目", "取值或说明"], records, wide=True)
    # 绘图数值保留完整精度，供复现论文曲线。
    for name, values in [("温度绘图数据", T), ("水分绘图数据", C)]:
        ts = np.arange(0, T_END+1, 60)
        add_sheet(wb, name, ["时间/h", 0, .5, 1, 1.5, 2],
                  ([t/3600, *values[t, PAPER_COLS]] for t in ts))
    wb.save(DATA_DIR / "第2问_表3表4与数值检查.xlsx")
    # 7 绘制各径向位置的变化曲线，不设图内标题。
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    styles = ["-", "-", "-", "-", "-"]
    colors = ["#4472C4", "#ED7D31", "#70AD47", "#A64D79", "#5B9BD5"]
    for name, values, unit in [("温度", T, "温度/°C"), ("水分浓度", C, "水分浓度/(kg/kg)")]:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for col, style, color in zip(PAPER_COLS, styles, colors):
            ax.plot(np.arange(T_END+1)/3600, values[:, col], color=color, ls=style,
                    lw=1.7, label=f"r={col/10:g} cm")
            ax.scatter(PAPER_TIMES/3600, values[PAPER_TIMES, col], s=15,
                       color="#FFC000", edgecolors="#9C6500", linewidths=.3, zorder=3)
        ax.set_xlabel("时间/h")
        ax.set_ylabel(unit)
        ax.set_xlim(0, 3)
        ax.tick_params(direction="in")
        ax.grid(color="#E5E5E5", lw=.5)
        ax.legend(frameon=True, fancybox=False, facecolor="white", edgecolor="black", fontsize=9)
        fig.tight_layout()
        fig.savefig(DATA_DIR/f"第2问_药材{name}变化图.png", dpi=300, facecolor="white")
        plt.close(fig)

    # 半圆柱截面分布：六个报告时刻各用一个子图，径向结果关于中心轴镜像展开。
    r_out = np.arange(21) * OUTPUT_DR
    xy = np.linspace(-R, R, 241)
    xx, yy = np.meshgrid(xy, xy)
    rr = np.sqrt(xx**2 + yy**2)
    mask = (rr <= R) & (yy >= 0)
    for name, values, unit, cmap in [("温度", T, "温度/°C", "YlOrRd"),
                                      ("水分浓度", C, "水分浓度/(kg/kg)", "YlGnBu")]:
        fig, axes = plt.subplots(3, 2, figsize=(10.2, 8.4))
        fig.subplots_adjust(left=0.18 if name == "温度" else 0.08,
                            right=0.92 if name == "水分浓度" else 0.88,
                            bottom=0.025, top=0.995, wspace=0.16, hspace=0.0)
        levels = np.linspace(float(values[PAPER_TIMES].min()), float(values[PAPER_TIMES].max()), 24)
        contour = None
        for ax, ti in zip(axes.flat, PAPER_TIMES):
            radial = np.interp(np.clip(rr, 0, R), r_out, values[ti, :])
            field = np.where(mask, radial, np.nan)
            contour = ax.contourf(xx * 100, yy * 100, field, levels=levels, cmap=cmap)
            ax.contour(xx * 100, yy * 100, field, levels=levels[::4], colors="#4472C4", linewidths=.35, alpha=.7)
            ax.set_aspect("equal")
            ax.set_xlim(-2.05, 2.05); ax.set_ylim(0, 2.05)
            ax.set_xlabel("横向距离/cm", fontsize=9)
            ax.set_ylabel("高度/cm", fontsize=9)
            ax.text(0.04, 0.86, f"t={ti/3600:.1f} h", transform=ax.transAxes,
                    fontsize=10, color="black", bbox=dict(facecolor="white", edgecolor="none", alpha=.75, pad=1.5))
            ax.tick_params(direction="in", labelsize=8)
        # 温度图色标置于左侧，水分浓度图保持右侧
        cbar = fig.colorbar(contour, ax=axes.ravel().tolist(), shrink=.98,
                            pad=.075 if name == "温度" else .075,
                            fraction=.040, location="left" if name == "温度" else "right")
        cbar.set_label(unit)
        if name == "温度":
            cbar.ax.yaxis.set_ticks_position("left")
            cbar.ax.yaxis.set_label_position("left")
        fig.savefig(DATA_DIR / f"第2问_{name}半圆柱截面分布图.png", dpi=300, facecolor="white")
        plt.close(fig)
    print("3 h中心及表面温度/°C：", np.round(T[-1, [0, -1]], 4))
    print("3 h中心及表面水分浓度/(kg/kg)：", np.round(C[-1, [0, -1]], 4))


if __name__ == "__main__":
    main()
