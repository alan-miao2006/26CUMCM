"""以已有60 s时间网格为基础，将烘干临界区间二分至1 s。

运行：python 第3问_二分法定位烘干时间.py
依赖：numpy、pandas、scipy、matplotlib、openpyxl。
输入：同目录第3问_恒温干燥求解.py及其已提交输入文件。
主程序重算60 s基线以取得未经四舍五入的内部场，并更新result3.xlsx。
二分仅细化最后时间区间，不代表全程时间与空间误差小于1 s。
"""
from pathlib import Path
import runpy
import shutil

import numpy as np
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

# 1 重算原时间网格，提取最后一个未达标时间层的完整状态。
base = Path(__file__).resolve().parent
data = base.parent / '数据'
state = runpy.run_path(str(base / '第3问_恒温干燥求解.py'))
q2, geo = state['q2'], state['geo']
t0 = int(state['rowsC'][-2][0])
T0, C0 = state['rowsT'][-2][1], state['rowsC'][-2][1]
left, right = t0, int(state['crit'])
limit, tol, max_iter = 0.15, 1e-11, 100

# 2 每次从固定的左侧基准场重算至候选时刻，使用原CN与Picard格式。
def evaluate(t, max_step=60):
    T, C = T0.copy(), C0.copy()
    now = float(t0)
    while now < t:
        dt = min(max_step, t - now)
        a, b = q2.operators(T, C, geo)
        rhs_t = T + dt * q2.product(a, T, 50) / 2
        rhs_c = C + dt * q2.product(b, C, .05) / 2
        nt, nc = T.copy(), C.copy()
        for _ in range(max_iter):
            a, b = q2.operators(nt, nc, geo)
            xt = q2.implicit_step(a, rhs_t, dt, 50)
            xc = q2.implicit_step(b, rhs_c, dt, .05)
            err = max(np.max(abs(xt-nt)), np.max(abs(xc-nc)))
            nt, nc = xt, xc
            if err < tol:
                break
        else:
            raise RuntimeError(f'{t} s的Picard迭代未收敛。')
        T, C = nt, nc
        now += dt
    return float(C.max()), C

assert evaluate(left)[0] >= limit and evaluate(right)[0] < limit
records = []
intervals = [(0, left, right)]
# 3 在整数秒上二分，始终保持左端未达标、右端达标。
while right - left > 1:
    mid = (left + right) // 2
    cmax, _ = evaluate(mid)
    records.append([len(records)+1, left, right, mid, cmax, cmax-limit,
                    '达标' if cmax < limit else '未达标'])
    if cmax < limit:
        right = mid
    else:
        left = mid
    intervals.append((len(records), left, right))
cl, _ = evaluate(left)
cr, final_c = evaluate(right)
assert cl >= limit > cr and right-left == 1

# 4 用最后区间内1 s子步独立复核，保留完整精度用于阈值判定。
checks = [[t, evaluate(t)[0], evaluate(t, 1)[0]] for t in [left, right]]
wb = Workbook()
wb.remove(wb.active)
for name, headers, rows in [
    ('结果', ['项目', '值'], [
        ['60 s网格首次达标时间/s', state['crit']], ['最终未达标时间/s', left],
        ['最早达标整数秒/s', right], ['烘干总时间/h', right/3600],
        ['恒温阶段时长/h', (right-10800)/3600], ['左端最大水分浓度', cl],
        ['右端最大水分浓度', cr], ['最终区间宽度/s', right-left],
        ['精度说明', '1 s为最后区间定位宽度；未验证全程离散误差小于1 s']]),
    ('二分过程', ['次数','左端/s','右端/s','中点/s','最大水分浓度','与0.15的差','判定'], records),
    ('最后区间1秒子步复核', ['时刻/s','单步CN最大水分浓度','1 s子步最大水分浓度'], checks),
    ('结束时径向水分浓度', ['距离/cm','水分浓度/(kg/kg)'],
     [[i/10,float(v)] for i,v in enumerate(np.interp(np.arange(21)*.001,geo[0],final_c))]),
    ('区间绘图数据', ['次数','左端/s','右端/s'], intervals)]:
    ws = wb.create_sheet(name)
    ws.append(headers)
    for row in rows:
        ws.append(row)
    e = Side(style='thin',color='000000')
    for row in ws:
        for cell in row:
            cell.border = Border(left=e,right=e,top=e,bottom=e)
            cell.font = Font(name='宋体',size=11,bold=cell.row==1)
            cell.alignment = Alignment(horizontal='center',wrap_text=True)
            if isinstance(cell.value,float): cell.number_format='0.000000000000'
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=25
    ws.column_dimensions['A'].width=34
    ws.freeze_panes='A2'
wb.save(data/'第3问_二分法临界时间.xlsx')

# 5 参考阶梯区间图：第0次为初始区间，菱形为本次实际试算中点。
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','SimHei']
plt.rcParams['axes.unicode_minus'] = False
fig, ax = plt.subplots(figsize=(9,5.2))
steps, lower, upper = np.asarray(intervals).T
ax.fill_between(steps,lower,upper,step='post',color='#DFEBFD',
                alpha=.85,label='当前二分区间',zorder=1)
ax.step(steps,lower,where='post',color='#F04B16',lw=1.5,
        marker='o',ms=4,mec='white',mew=.5,label='未达标端点',zorder=3)
ax.step(steps,upper,where='post',color='#138B39',lw=1.5,
        marker='s',ms=4.5,mec='white',mew=.5,label='达标端点',zorder=3)
ax.scatter([x[0] for x in records],[x[3] for x in records],
           marker='D',s=25,color='#2455E6',edgecolors='white',linewidths=.5,
           label='试算中点',zorder=4)
ax.axhspan(left,right,color='#FFF0B3',alpha=.75,
           label=f'最终区间 [{left}, {right}] s',zorder=0)
ax.annotate(f'最终收敛区间\n[{left}, {right}] s',
            xy=(steps[-1],(left+right)/2),xytext=(4.0,t0+22),
            fontsize=9,bbox=dict(boxstyle='square,pad=.3',fc='white',ec='#D5A444',lw=.8),
            arrowprops=dict(arrowstyle='-',color='#555555',lw=.7))
ax.set_xlabel('二分迭代次数')
ax.set_ylabel('烘干总时间/s')
ax.set_xticks(steps)
ax.set_xlim(-.15,steps[-1]+.2)
ax.set_ylim(t0-2,int(state['crit'])+3)
ax.ticklabel_format(axis='y',style='plain',useOffset=False)
ax.grid(color='#DADADA',linestyle=':',linewidth=.6)
ax.set_axisbelow(True)
ax.tick_params(direction='in',labelsize=9)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower right',fontsize=8,framealpha=1,
          facecolor='white',edgecolor='#D3D7DE',fancybox=False)
fig.tight_layout()
fig.savefig(data/'第3问_二分法定位过程图.png',dpi=300,facecolor='white')
plt.close(fig)
target = base.parent.parent/'验证第一问答案'
for name in ['第3问_二分法临界时间.xlsx','第3问_二分法定位过程图.png']:
    shutil.copy2(data/name,target/'数据'/name)
shutil.copy2(Path(__file__),target/'代码'/Path(__file__).name)
print(f'最终区间：[{left}, {right}] s；最早达标整数秒：{right} s = {right/3600:.8f} h')
print(f'端点最大水分浓度：{cl:.12f}, {cr:.12f}')
print('最后区间1 s子步复核：',checks)
