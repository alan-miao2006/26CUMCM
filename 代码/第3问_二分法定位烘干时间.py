"""第三问：严格二分并把临界时间区间缩小至1 s以内。

运行：python 第3问_二分法定位烘干时间.py
依赖：numpy、pandas、scipy、matplotlib、openpyxl。
输入：../../支撑材料1/数据/result2.xlsx，以及同目录对应的第二问核心代码。
输出：../数据/第3问_二分法临界时间_复核.xlsx、../数据/第3问_二分法定位过程图_复核.png。
沿用既有物理模型、内部径向网格及3 h输入，不改写result3.xlsx。
精度含义：最终区间宽度小于1 s；不将其解释为全程PDE离散误差小于1 s。
"""

# 1 导入库与相对路径
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import importlib.util
import shutil
import runpy

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, Side, PatternFill
from openpyxl.utils import get_column_letter

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT_DIR = BASE.parent / "数据"
SOURCE_DIR = ROOT / "支撑材料1"
VALID_DIR = ROOT / "验证第一问答案"
Q2_PATH = SOURCE_DIR / "代码" / "第2问_传热传质方程求解.py"
RESULT2_PATH = SOURCE_DIR / "数据" / "result2.xlsx"

# 2 集中设置模型与数值参数
DT = 60.0                 # 粗搜索时间步长，s
DR = 0.001                # 基础径向步长，m；保留原代码表面局部加密
T_START = 10800.0         # 从第二问3 h状态接续，所有时间从烘干开始计
T_MAX = 300000.0          # 搜索时间上限，s
T_AIR, C_AIR = 50.0, 0.05
LIMIT = 0.15             # 达标条件为全径向节点C < LIMIT，kg/kg
WIDTH_TOL = 1.0          # 要求最终区间严格小于1 s
LOCAL_DT = 1.0           # 所有中点从固定起点用至多1 s子步重算
CHECK_DT = 0.5           # 最后区间端点独立时间加密复核
TOL_T, TOL_C = 1e-10, 1e-12
MAX_ITER, MAX_BISECT = 100, 40

spec = importlib.util.spec_from_file_location("q2_core", Q2_PATH)
q2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q2)
geo = q2.geometry(DR)
r = geo[0]
out_r = np.arange(21) * 0.001
t2 = pd.read_excel(RESULT2_PATH, sheet_name="温度")
c2 = pd.read_excel(RESULT2_PATH, sheet_name="水分浓度")
for df in [t2, c2]:
    if float(df.iloc[-1, 0]) != T_START:
        raise ValueError("第二问结果最后时刻不是10800 s。")
    if not np.allclose(np.array(df.columns[1:], float), out_r * 100):
        raise ValueError("第二问径向表头必须为0、0.1、…、2 cm。")
T3 = np.interp(r, out_r, t2.iloc[-1, 1:].to_numpy(float))
C3 = np.interp(r, out_r, c2.iloc[-1, 1:].to_numpy(float))

# 3 Crank-Nicolson与Picard迭代：温度、水分分别满足各自的误差限
def step_cn(T, C, dt):
    op_t, op_c = q2.operators(T, C, geo)
    rhs_t = T + dt * q2.product(op_t, T, T_AIR) / 2
    rhs_c = C + dt * q2.product(op_c, C, C_AIR) / 2
    nt, nc = T.copy(), C.copy()
    for _ in range(MAX_ITER):
        next_t, next_c = q2.operators(nt, nc, geo)
        xt = q2.implicit_step(next_t, rhs_t, dt, T_AIR)
        xc = q2.implicit_step(next_c, rhs_c, dt, C_AIR)
        err_t = float(np.max(np.abs(xt - nt)))
        err_c = float(np.max(np.abs(xc - nc)))
        nt, nc = xt, xc
        if err_t < TOL_T and err_c < TOL_C:
            if not np.isfinite(nt).all() or not np.isfinite(nc).all() or np.any(nc <= 0):
                raise RuntimeError("时间推进出现非有限值或非正水分浓度。")
            return nt, nc
    raise RuntimeError(f"Picard未收敛：dt={dt:g} s，温度差{err_t:g}，水分差{err_c:g}")

# 4 重算60 s网格，保存最后一个未达标状态
time = T_START
T, C = T3.copy(), C3.copy()
while time < T_MAX and float(C.max()) >= LIMIT:
    anchor_t, anchor_T, anchor_C = time, T.copy(), C.copy()
    T, C = step_cn(T, C, DT)
    time += DT
if float(C.max()) >= LIMIT:
    raise RuntimeError("搜索时间上限内未达标。")
coarse_end = time

@lru_cache(maxsize=None)
def evaluate(t, sub_step=LOCAL_DT):
    """每个候选时刻都从同一anchor场重算，不用更新后的左端场替换基准。"""
    if not anchor_t <= t <= coarse_end:
        raise ValueError("候选时刻超出最后60 s区间。")
    T, C = anchor_T.copy(), anchor_C.copy()
    now = anchor_t
    while now < t:
        step = min(sub_step, t - now)
        T, C = step_cn(T, C, step)
        now += step
    return float(C.max()), C

left, right = anchor_t, coarse_end
cl, cr = evaluate(left)[0], evaluate(right)[0]
if not cl >= LIMIT > cr:
    raise RuntimeError("1 s子步重算后端点不再跨越阈值，需要重新确定区间。")
initial_left, initial_right = left, right

# 5 标准实数二分：中点精确取(a+b)/2，每次宽度严格减半
records = []
for k in range(1, MAX_BISECT + 1):
    if right - left < WIDTH_TOL:
        break
    a, b = left, right
    mid = (a + b) / 2
    cm = evaluate(mid)[0]
    if cm < LIMIT:
        right, cr = mid, cm
        flag = "达标"
    else:
        left, cl = mid, cm
        flag = "未达标"
    assert cl >= LIMIT > cr
    assert right - left == (b - a) / 2
    records.append([k, a, b, b-a, mid, cm, cm-LIMIT, flag,
                    left, right, right-left, cl, cr])
else:
    raise RuntimeError("超过二分次数上限。")
assert right - left < WIDTH_TOL

# 6 复核所有中点和端点，以及最早达标整数秒；0.5 s步长从同一基准独立重算
integer_time = int(np.ceil(right))
while evaluate(integer_time - 1)[0] < LIMIT:
    integer_time -= 1
assert evaluate(integer_time-1)[0] >= LIMIT > evaluate(integer_time)[0]
verify_times = sorted({initial_left, initial_right, left, right, integer_time-1,
                       integer_time, *[row[4] for row in records]})
checks = []
for t in verify_times:
    c1, c05 = evaluate(t)[0], evaluate(t, CHECK_DT)[0]
    agree = (c1 < LIMIT) == (c05 < LIMIT)
    if not agree:
        raise RuntimeError(f"{t:g} s在1 s与0.5 s子步下判定不同。")
    checks.append([t, c1, c05, c1-LIMIT, c05-LIMIT, abs(c1-c05),
                   "达标" if c1 < LIMIT else "未达标", "一致"])

scan_times = np.arange(initial_left, initial_right + 1, 1)
scan_c = np.array([evaluate(float(t))[0] for t in scan_times])
if np.any(np.diff(scan_c) >= 0):
    raise RuntimeError("最后区间的逐秒最大水分浓度不是严格递减。")
_, final_c = evaluate(integer_time)

# 7 输出表格，浓度保留足够显示位以区分0.15两侧，绝不按显示值判定
OUT_DIR.mkdir(parents=True, exist_ok=True)
wb = Workbook()
wb.remove(wb.active)

def add_sheet(name, headers, rows, widths):
    ws = wb.create_sheet(name)
    ws.append(headers)
    for row in rows:
        ws.append(row)
    edge = Side(style="thin", color="000000")
    for row in ws:
        for cell in row:
            cell.border = Border(left=edge, right=edge, top=edge, bottom=edge)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.fill = PatternFill("solid", fgColor="FFFFFF")
            cell.font = Font(name="宋体", size=11, bold=cell.row == 1, color="000000")
            if isinstance(cell.value, float):
                cell.number_format = "0.0000" if abs(cell.value) >= 1 else "0.000000000000"
    for j, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.row_dimensions[1].height = 48
    for i in range(2, ws.max_row + 1):
        ws.row_dimensions[i].height = 30
    ws.freeze_panes = "B2"
    ws.sheet_view.showGridLines = False
    return ws

summary = [
    ["60 s网格最后未达标时间/s", initial_left],
    ["60 s网格首次达标时间/s", initial_right],
    ["最终区间左端/s", left], ["最终区间右端/s", right],
    ["最终区间宽度/s", right-left], ["二分次数", len(records)],
    ["左端最大水分浓度/(kg/kg)", cl], ["右端最大水分浓度/(kg/kg)", cr],
    ["最早达标整数秒/s", integer_time], ["对应烘干总时间/h", integer_time/3600],
    ["上一整数秒最大水分浓度", evaluate(integer_time-1)[0]],
    ["达标整数秒最大水分浓度", evaluate(integer_time)[0]],
    ["子步加密最大浓度差", max(row[5] for row in checks)],
    ["精度含义", "最终区间宽度<1 s；未验证全程PDE离散误差<1 s"],
]
ws = add_sheet("结果", ["项目", "值"], summary, [37, 65])
ws.row_dimensions[len(summary)+1].height = 40
ws.cell(6, 2).number_format = "0.0000"
ws.cell(14, 2).number_format = "0.000000E+00"
headers = ["次数", "更新前左端/s", "更新前右端/s", "更新前宽度/s",
           "实际中点/s", "中点最大水分浓度", "中点浓度减0.15", "中点判定",
           "更新后左端/s", "更新后右端/s", "更新后宽度/s",
           "更新后左端最大浓度", "更新后右端最大浓度"]
ws = add_sheet("二分过程", headers, records, [7,18,18,15,18,22,20,12,18,18,15,22,22])
for row in ws.iter_rows(min_row=2):
    for j in [1,2,3,4,8,9,10]:
        row[j].number_format = "0.0000"
    row[6].number_format = "0.000000000000E+00"

ws = add_sheet("时刻复核",
    ["时刻/s", "1 s子步最大浓度", "0.5 s子步最大浓度", "1 s子步浓度减0.15",
     "0.5 s子步浓度减0.15", "两种子步浓度绝对差", "1 s子步判定", "两种判定"],
    checks, [18,23,23,25,25,25,14,14])
for row in ws.iter_rows(min_row=2):
    for j in [3,4,5]:
        row[j].number_format = "0.000000000000E+00"
ws = add_sheet("结束时径向水分浓度", ["整数秒/s", "距离/cm", "水分浓度/(kg/kg)"],
          [[integer_time, i/10, float(v)] for i,v in enumerate(np.interp(out_r,r,final_c))],
          [18,18,26])
for row in ws.iter_rows(min_row=2):
    row[1].number_format = "0.0"
meta = [
    ["输入初值", str(RESULT2_PATH.relative_to(ROOT))+"，10800 s温度与水分浓度"],
    ["初值文件SHA256", sha256(RESULT2_PATH.read_bytes()).hexdigest()],
    ["数值核心", str(Q2_PATH.relative_to(ROOT))],
    ["数值核心SHA256", sha256(Q2_PATH.read_bytes()).hexdigest()],
    ["模型参数", "R=0.02 m；h=25 W/(m²·K)；β=8×10^-7 m/s；T_air=50 ℃；C_air=0.05 kg/kg"],
    ["基础空间步长/m", DR], ["内部节点数", len(r)],
    ["粗搜索时间步长/s", DT], ["固定重算起点/s", anchor_t],
    ["局部时间子步/s", LOCAL_DT], ["复核子步/s", CHECK_DT],
    ["Picard温度误差限/℃", TOL_T], ["Picard水分误差限/(kg/kg)", TOL_C],
    ["最大Picard次数", MAX_ITER], ["二分中点", "m=(a+b)/2，不对时间取整"],
    ["达标规则", "F(t)=max_i C_i(t)-0.15；F(a)≥0，F(b)<0"],
    ["终止规则", "b-a<1 s，区间宽度每次减半"],
    ["图中每次试算", "二分过程A列为横坐标；B、C列为更新前阶梯端点；E列为蓝色菱形中点"],
    ["图中结束状态", "结束位置无试算中点，只显示最后一行I、J列的最终区间，宽度0.9375 s"],
    ["一致性检查", "保存xlsx后重新读取二分过程，核对中点、判定、区间衔接和宽度后再绘图"],
]
ws = add_sheet("方法与数据来源", ["项目", "说明"], meta, [34,95])
for i in range(2, ws.max_row+1):
    ws.row_dimensions[i].height = 40
for i in [13,14]:
    ws.cell(i,2).number_format = "0.00E+00"
for i in [7,9,10,11,12]:
    ws.cell(i,2).number_format = "0.0000"
out_xlsx = OUT_DIR / "第3问_二分法临界时间_复核.xlsx"
wb.save(out_xlsx)

# 8 从已保存的Excel回读，所有图形坐标只取表内数值
saved = load_workbook(out_xlsx, read_only=True, data_only=True)
plot_rows = list(saved["二分过程"].values)[1:]
saved.close()
for k, row in enumerate(plot_rows):
    n,a,b,w,m,cm,f,flag,l,u,width,ca,cb = row
    np.testing.assert_allclose(np.array(row[:7],float), np.array(records[k][:7],float),
                               rtol=1e-14, atol=1e-16)
    assert m == (a+b)/2 and w == b-a and width == w/2
    assert ca >= LIMIT > cb
    assert flag == ("达标" if f < 0 else "未达标")
    assert (l,u) == ((a,m) if f<0 else (m,b))
    if k:
        assert (a,b) == tuple(plot_rows[k-1][8:10])
    assert abs((cm-LIMIT)-f) < 1e-15
assert plot_rows[-1][10] < WIDTH_TOL

runpy.run_path(str(BASE / "第3问_二分法过程图.py"))
out_png = OUT_DIR / "第3问_二分法定位过程图_复核.png"

# 9 同步本次输出；不覆盖输入文件或result3.xlsx
for path in [out_xlsx,out_png]:
    target = VALID_DIR / "数据" / path.name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,target)
shutil.copy2(Path(__file__),VALID_DIR / "代码" / Path(__file__).name)
print(f"最终区间：[{left:.4f}, {right:.4f}] s；宽度 {right-left:.4f} s；二分 {len(records)} 次")
print(f"端点浓度：{cl:.12f}，{cr:.12f}")
print(f"最早达标整数秒：{integer_time} s = {integer_time/3600:.8f} h")
print(f"子步加密最大浓度差：{max(row[5] for row in checks):.3e}")
for row in records:
    print(f"{row[0]}：[{row[1]:.4f},{row[2]:.4f}] -> 中点 {row[4]:.4f}，F={row[6]:+.12e}，"
          f"{row[7]} -> [{row[8]:.4f},{row[9]:.4f}]，宽度{row[10]:.4f}")
