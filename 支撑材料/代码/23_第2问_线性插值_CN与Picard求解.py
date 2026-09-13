"""CUMCM 2026 A题问题二：Crank-Nicolson + Picard 非线性求解。

运行：python 第2问_线性插值_CN与Picard求解.py
输入：../数据/附件1_原始数据.xlsx，../数据/附件3_result2模板.xlsx
输出：../数据/插值result2.xlsx（温度、水分浓度均为逐秒、0.1 cm 间隔）
"""
from pathlib import Path
import shutil
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent / "数据"
RADIUS, DR, T_END = 0.02, 0.001, 10800.0       # m, m, s
N = 21
R = np.arange(N) * DR
H, HM = 25.0, 8e-7                              # W/(m² K), m/s
MAX_ITER, TOL_T, TOL_C = 50, 1e-10, 1e-11


def read_air_data():
    ws = openpyxl.load_workbook(ROOT / "附件1_原始数据.xlsx", data_only=True).active
    rows = list(ws.values)[1:]
    return (np.asarray([x[0] for x in rows], float),
            np.asarray([x[1] for x in rows], float),
            np.asarray([x[2] for x in rows], float))


TIME_AIR, TEMP_AIR, MOIST_AIR = read_air_data()


def air(t):
    """附件1的60 s 数据作分段线性插值。"""
    return (np.interp(t, TIME_AIR, TEMP_AIR),
            np.interp(t, TIME_AIR, MOIST_AIR))


def rho(c): return 650.0 + 128.0 * c
def cp(c): return 1450.0 + 2736.0 * c / (c + 1.0)
def cond(c): return 0.21 + 0.38 * c / (c + 1.0)
def diffusivity(c, temp):
    return 2.4e-3 * np.exp(-0.45 / c) * np.exp(-3850.0 / (temp + 273.15))


def harmonic_face(x):
    """相邻节点间的调和平均系数，保证界面通量连续。"""
    return 2.0 * x[:-1] * x[1:] / (x[:-1] + x[1:])


def operator_temperature(c_guess, temp_env):
    """返回 L_T 和边界源项 b_T，使 T_t=L_T T+b_T。"""
    kk = cond(c_guess)
    kf = harmonic_face(kk)
    lower = np.zeros(N - 1); diagonal = np.zeros(N); upper = np.zeros(N - 1)
    source = np.zeros(N)
    capacity = rho(c_guess) * cp(c_guess)
    for i in range(N):
        rw = 0.0 if i == 0 else R[i] - DR / 2
        re = RADIUS if i == N - 1 else R[i] + DR / 2
        volume = re * re - rw * rw
        scale = 2.0 / (volume * capacity[i])
        if i > 0:
            aw = scale * rw * kf[i - 1] / DR
            lower[i - 1] = aw
            diagonal[i] -= aw
        if i < N - 1:
            ae = scale * re * kf[i] / DR
            upper[i] = ae
            diagonal[i] -= ae
        else:
            ab = scale * re * H
            diagonal[i] -= ab
            source[i] = ab * temp_env
    return lower, diagonal, upper, source


def operator_moisture(c_guess, t_guess, moist_env):
    """返回 L_C 和边界源项 b_C，使 C_t=L_C C+b_C。"""
    df = harmonic_face(diffusivity(c_guess, t_guess))
    lower = np.zeros(N - 1); diagonal = np.zeros(N); upper = np.zeros(N - 1)
    source = np.zeros(N)
    for i in range(N):
        rw = 0.0 if i == 0 else R[i] - DR / 2
        re = RADIUS if i == N - 1 else R[i] + DR / 2
        volume = re * re - rw * rw
        scale = 2.0 / volume
        if i > 0:
            aw = scale * rw * df[i - 1] / DR
            lower[i - 1] = aw
            diagonal[i] -= aw
        if i < N - 1:
            ae = scale * re * df[i] / DR
            upper[i] = ae
            diagonal[i] -= ae
        else:
            ab = scale * re * HM
            diagonal[i] -= ab
            source[i] = ab * moist_env
    return lower, diagonal, upper, source


def tri_mv(lower, diagonal, upper, x):
    y = diagonal * x
    y[1:] += lower * x[:-1]
    y[:-1] += upper * x[1:]
    return y


def thomas(lower, diagonal, upper, rhs):
    """解三对角线性方程组。"""
    a, b, c, d = lower.copy(), diagonal.copy(), upper.copy(), rhs.copy()
    for i in range(1, N):
        w = a[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    x = np.empty(N)
    x[-1] = d[-1] / b[-1]
    for i in range(N - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def cn_solve(old, lower, diagonal, upper, source_n, source_np1, dt):
    """系数冻结后的一步 Crank-Nicolson 求解。"""
    rhs = old + dt / 2 * (tri_mv(lower, diagonal, upper, old) + source_n + source_np1)
    return thomas(-dt / 2 * lower, 1.0 - dt / 2 * diagonal, -dt / 2 * upper, rhs)


def one_step(t, dt, old_t, old_c):
    """一个时间层的 Picard 迭代；系数由本轮猜测值更新。"""
    ten, cen = air(t)
    tep, cep = air(t + dt)
    tg, cg = old_t.copy(), old_c.copy()
    for m in range(MAX_ITER):
        lt, dtg, ut, st_n = operator_temperature(cg, ten)
        _, _, _, st_p = operator_temperature(cg, tep)
        lc, dcg, uc, sc_n = operator_moisture(cg, tg, cen)
        _, _, _, sc_p = operator_moisture(cg, tg, cep)
        tn = cn_solve(old_t, lt, dtg, ut, st_n, st_p, dt)
        cn = cn_solve(old_c, lc, dcg, uc, sc_n, sc_p, dt)
        if np.max(np.abs(tn - tg)) < TOL_T and np.max(np.abs(cn - cg)) < TOL_C:
            return tn, cn, m + 1
        tg, cg = tn, cn
    raise RuntimeError(f"t={t:.3f} s 的 Picard 迭代未在 {MAX_ITER} 次内收敛")


def step_size(t):
    """在6890～6910 s和8870～8890 s保留0.2 s步长，其余为1 s；边界始终线性插值。"""
    return 0.2 if (6890.0 <= t < 6910.0 or 8870.0 <= t < 8890.0) else 1.0


def solve():
    temp = np.full(N, 28.0)
    moist = np.full(N, 2.55)
    temp_out = np.empty((int(T_END) + 1, N)); temp_out[0] = temp
    moist_out = np.empty((int(T_END) + 1, N)); moist_out[0] = moist
    t, max_picard = 0.0, 0
    while t < T_END - 1e-12:
        dt = min(step_size(t), T_END - t)
        # 保证每个整数秒都是输出节点，且6900、8880 s被显式命中。
        next_integer = np.floor(t + 1e-10) + 1.0
        dt = min(dt, next_integer - t)
        temp, moist, count = one_step(t, dt, temp, moist)
        max_picard = max(max_picard, count)
        t = round(t + dt, 10)
        if abs(t - round(t)) < 1e-9:
            index = int(round(t))
            temp_out[index], moist_out[index] = temp, moist
    return temp_out, moist_out, max_picard


def write_result(temp, moist):
    target = ROOT / "插值result2.xlsx"
    shutil.copyfile(ROOT / "附件3_result2模板.xlsx", target)
    book = openpyxl.load_workbook(target)
    for name, values in (("温度", temp), ("水分浓度", moist)):
        ws = book[name]
        ws.delete_rows(1, ws.max_row)
        ws.append(["时间"] + [round(100 * x, 1) for x in R])
        for sec, row in enumerate(values):
            ws.append([sec] + [round(float(x), 4) for x in row])
        for cell in ws[1]: cell.number_format = "0.0"
        for row in ws.iter_rows(min_row=2, min_col=2):
            for cell in row: cell.number_format = "0.0000"
    book.save(target)
    return target


if __name__ == "__main__":
    T, C, iteration_max = solve()
    output = write_result(T, C)
    print(f"最大 Picard 迭代次数：{iteration_max}")
    print("3 h 温度：", " ".join(f"{x:.4f}" for x in T[-1, [0, 5, 10, 15, 20]]))
    print("3 h 水分浓度：", " ".join(f"{x:.4f}" for x in C[-1, [0, 5, 10, 15, 20]]))
    print(output)
