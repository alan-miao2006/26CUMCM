"""按参考图风格重绘二分过程，不重新求解或修改水分数据。

输入：../数据/第3问_二分法临界时间_复核.xlsx。
输出：../数据/第3问_二分法定位过程图_复核.png。
运行：python 第3问_二分法过程图.py；依赖numpy、matplotlib、openpyxl。
横坐标1~6为每次试算前区间及其中点，“结束”仅表示最后一次更新后的区间。
"""
from pathlib import Path
import shutil

import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook

# 1 读取已经核验的二分记录，不改动计算数据
base = Path(__file__).resolve().parent
data = base.parent / '数据'
book = load_workbook(data / '第3问_二分法临界时间_复核.xlsx',
                     read_only=True, data_only=True)
rows = list(book['二分过程'].values)[1:]
book.close()
for i, row in enumerate(rows):
    n,a,b,width,m,cm,f,flag,l,u,after,cl,cr = row
    assert m == (a+b)/2 and after == width/2
    assert cl >= 0.15 > cr
    if i:
        assert (a,b) == tuple(rows[i-1][8:10])
left, right = rows[-1][8:10]
assert right-left < 1

# 2 每个试算序号均使用表格的更新前端点与实际中点，最后另列结束状态
n = np.array([row[0] for row in rows], dtype=float)
x = np.r_[n,n[-1]+1]
lower = np.r_[[row[1] for row in rows],left]
upper = np.r_[[row[2] for row in rows],right]
middle = np.array([row[4] for row in rows])

# 3 阶梯区间图：配色、点型、填充和标注沿用参考图
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
fig, ax = plt.subplots(figsize=(9.6,5.2))
ax.fill_between(x,lower,upper,step='mid',color='#DFEBFD',alpha=.9,
                label='当前二分区间（试算前）',zorder=1)
ax.step(x,lower,where='mid',color='#F04B16',lw=1.4,marker='o',ms=4,
        markeredgecolor='white',markeredgewidth=.5,label='不可行端点（未达标）',zorder=3)
ax.step(x,upper,where='mid',color='#138B39',lw=1.4,marker='s',ms=4.5,
        markeredgecolor='white',markeredgewidth=.5,label='可行端点（达标）',zorder=3)
ax.scatter(n,middle,marker='D',s=26,color='#2455E6',edgecolors='white',
           linewidths=.5,label='试算中点',zorder=4)
ax.axhspan(left,right,color='#FFF0B3',alpha=.8,
           label=f'最终区间 [{left:.4f}, {right:.4f}] s',zorder=0)
ax.annotate(f'最终收敛区间\n[{left:.4f}, {right:.4f}] s',
            xy=(x[-1],(left+right)/2),xytext=(4.7,lower.min()+28),
            fontsize=9,bbox=dict(boxstyle='square,pad=.3',fc='white',ec='#D5A444',lw=.8),
            arrowprops=dict(arrowstyle='-',color='#555555',lw=.7))
ax.set_xlabel('二分迭代次数')
ax.set_ylabel('烘干总时间/s')
ax.set_xticks(x, [str(int(k)) for k in n]+['结束'])
ax.set_xlim(.55,x[-1]+.3)
ax.set_ylim(lower.min()-2,upper.max()+3)
ax.ticklabel_format(axis='y',style='plain',useOffset=False)
ax.grid(color='#DADADA',linestyle=':',linewidth=.6)
ax.set_axisbelow(True)
ax.tick_params(direction='in',labelsize=9)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='lower center',bbox_to_anchor=(.36,.015),fontsize=8,framealpha=1,facecolor='white',
          edgecolor='#D3D7DE',fancybox=False)
fig.tight_layout()
output = data/'第3问_二分法定位过程图_复核.png'
fig.savefig(output,dpi=300,facecolor='white')
plt.close(fig)

# 4 同步图片与绘图脚本
target = base.parents[1]/'验证第一问答案'
shutil.copy2(output,target/'数据'/output.name)
shutil.copy2(Path(__file__),target/'代码'/Path(__file__).name)
