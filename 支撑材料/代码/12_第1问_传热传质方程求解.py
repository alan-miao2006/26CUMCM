"""用线性插值边界求解第一问圆柱径向传热传质方程。

输入数据：数据/附件一线性插值.xlsx、数据/附件1_原始数据.xlsx。
输出数据：数据/result1.xlsx。
输出图片：两张三维场图、温度插值前原始散点图，均保存在数据目录。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

data_dir = Path(__file__).resolve().parent.parent / "数据"
boundary = pd.read_excel(data_dir / "附件一线性插值.xlsx", sheet_name="线性插值")
bt = boundary["时间/s"].to_numpy(float)
baT = boundary["烘房温度/°C"].to_numpy(float)
baC = boundary["烘房水分浓度/(kg/kg)"].to_numpy(float)
R, rho, cp, k, h, beta = 0.02, 820., 2600., 0.36, 25., 8e-7
C0, T0, t_end, dt, dr = 2.55, 28., 1800., 1., 0.001
tol, max_iter, relax = 1e-11, 60, 0.6

def T_air(t): return np.interp(t, bt, baT)
def C_air(t): return np.interp(t, bt, baC)
def D(C): return 7e-9 * np.exp(-0.89 / C)

def thomas(lo, di, up, rhs):
    b, d, c = di.copy(), rhs.copy(), up.copy()
    for i in range(1, len(b)):
        q = lo[i] / b[i-1]; b[i] -= q*c[i-1]; d[i] -= q*d[i-1]
    x = np.empty(len(b)); x[-1] = d[-1]/b[-1]
    for i in range(len(b)-2, -1, -1): x[i] = (d[i]-c[i]*x[i+1])/b[i]
    return x

def tri_product(lo, di, up, y):
    z = di*y; z[1:] += lo[1:]*y[:-1]; z[:-1] += up[:-1]*y[1:]; return z

def geometry(step):
    r = np.arange(0, R+step/2, step); rm=np.maximum(r-step/2,0); rp=np.minimum(r+step/2,R)
    return r, np.pi*(rp**2-rm**2), 2*np.pi*rm, 2*np.pi*rp

def op(face, V, Am, Ap, step, boundary_coef=0):
    lo=np.zeros(len(V)); up=np.zeros(len(V)); lo[1:]=face*Am[1:]/step/V[1:]; up[:-1]=face*Ap[:-1]/step/V[:-1]
    di=-(lo+up); di[-1]-=boundary_coef*2*np.pi*R/V[-1]; return lo,di,up

def solve(step_t=dt, step_r=dr):
    time=np.arange(0,t_end+step_t/2,step_t); r,V,Am,Ap=geometry(step_r); n=len(r)
    T=np.full(n,T0); C=np.full(n,C0); Tr=np.empty((len(time),n)); Cr=np.empty_like(Tr); Tr[0]=T; Cr[0]=C
    lo,di,up=op(np.full(n-1,k/(rho*cp)),V,Am,Ap,step_r,h/(rho*cp))
    ml= -step_t*lo/2; md=1-step_t*di/2; mu=-step_t*up/2; max_used=0
    for j in range(len(time)-1):
        t0,t1=time[j:j+2]
        rhs=tri_product(step_t*lo/2,1+step_t*di/2,step_t*up/2,T)
        rhs[-1]+=step_t/2*h/(rho*cp)*2*np.pi*R/V[-1]*(T_air(t0)+T_air(t1)); T=thomas(ml,md,mu,rhs)
        # C为题目定义的干基含水率，直接求解C的非线性扩散方程
        old=C.copy(); Dold=D(old); flo, fdi, fup=op((Dold[:-1]+Dold[1:])/2,V,Am,Ap,step_r,beta)
        rhs=tri_product(step_t*flo/2,1+step_t*fdi/2,step_t*fup/2,old)
        rhs[-1]+=step_t/2*beta*2*np.pi*R/V[-1]*(C_air(t0)+C_air(t1))
        new=old.copy()
        for it in range(1,max_iter+1):
            Dnew=D(new); flo,fdi,fup=op((Dnew[:-1]+Dnew[1:])/2,V,Am,Ap,step_r,beta)
            candidate=thomas(-step_t*flo/2,1-step_t*fdi/2,-step_t*fup/2,rhs)
            err=np.max(np.abs(candidate-new))
            if err<tol: break
            new=relax*candidate+(1-relax)*new
        if it==max_iter and err>=tol: raise RuntimeError(f"{t1}s水分迭代未收敛")
        max_used=max(max_used,it); C=candidate; Tr[j+1]=T; Cr[j+1]=C
    return time,r,Tr,Cr,max_used

def style(ws):
    ws.sheet_view.showGridLines=False; ws.freeze_panes="B2"; edge=Side(style="thin",color="000000")
    for row in ws.iter_rows():
        for c in row:
            c.fill=PatternFill("solid",fgColor="FFFFFF"); c.font=Font(name="宋体",size=10,bold=c.row==1,color="000000")
            c.border=Border(left=edge,right=edge,top=edge,bottom=edge); c.alignment=Alignment(horizontal="center",vertical="center")
            if isinstance(c.value,float): c.number_format="0.0000"
    ws.column_dimensions["A"].width=24
    for j in range(2,ws.max_column+1): ws.column_dimensions[chr(64+j)].width=11

# 采用细网格求解后抽样，得到题目要求的1 s、0.1 cm结果。
ft,fr,fT,fC,fiters=solve(0.5,0.0005)
idx_t=np.arange(0,len(ft),2); idx_r=np.arange(0,len(fr),2)
Tout=np.round(fT[np.ix_(idx_t,idx_r)],4); Cout=np.round(fC[np.ix_(idx_t,idx_r)],4)
time=ft[idx_t]; dist=np.round(fr[idx_r]*100,1)
with pd.ExcelWriter(data_dir/"result1.xlsx",engine="openpyxl") as writer:
    for name,values in [("温度",Tout),("水分浓度",Cout)]:
        df=pd.DataFrame(values,columns=dist); df.insert(0,"时间\\到药材中心的距离",time.astype(int)); df.to_excel(writer,sheet_name=name,index=False); style(writer.book[name])
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]; plt.rcParams["axes.unicode_minus"]=False
# 插值前仅保留烘房温度原始散点图。
raw = pd.read_excel(data_dir / "附件1_原始数据.xlsx", sheet_name="Sheet1")
raw = raw.loc[raw["时间"].between(0, 1800)].sort_values("时间")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.scatter(raw["时间"], raw["温度"], s=30, color="#E67E22", edgecolors="black", linewidths=0.45, alpha=0.9, label="附件一原始数据")
ax.set_xlabel("时间/s"); ax.set_ylabel("温度/°C"); ax.set_xlim(0, 1800); ax.tick_params(direction="in")
ax.grid(True, color="#D9E2F3", linewidth=.7, alpha=.8)
ax.legend(frameon=True, fancybox=False, framealpha=1, edgecolor="black", facecolor="white", fontsize=9)
fig.tight_layout(); fig.savefig(data_dir / "第1问_插值前烘房温度原始散点图.png", dpi=300, facecolor="white"); plt.close(fig)
# 三维时间-径向位置-物理量曲面图，绘图风格参考用户提供的示例。
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm
for values, zlabel, file, cmap_name in [
    (fT, "温度/°C", "第1问_温度三维分布图.png", "jet"),
    (fC, "水分浓度kg/kg", "第1问_水分浓度三维分布图.png", "GnBu"),
]:
    # 使用全部时间层和径向节点，横轴时间、纵轴r、竖轴为场变量。
    tt, rr = np.meshgrid(ft, fr * 100, indexing="ij")
    fig = plt.figure(figsize=(8.5, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(tt, rr, values, cmap=cmap_name, linewidth=0,
                              antialiased=True, rcount=220, ccount=41)
    ax.set_xlabel("时间/s", labelpad=8)
    ax.set_ylabel("径向位置 r/cm", labelpad=8)
    ax.set_zlabel(zlabel, labelpad=8)
    # 水分梯度主要集中在表面附近，采用更正面的径向视角突出该变化。
    if "水分" in file:
        ax.view_init(elev=24, azim=38)
    else:
        ax.view_init(elev=28, azim=-62)
    ax.set_xlim(0, 1800); ax.set_ylim(0, 2)
    ax.tick_params(axis="both", labelsize=9)
    cbar = fig.colorbar(surface, ax=ax, shrink=0.68, aspect=18, pad=0.12)
    cbar.set_label(zlabel)
    cbar.outline.set_linewidth(0.6)
    fig.tight_layout()
    fig.savefig(data_dir / file, dpi=300, facecolor="white")
    plt.close(fig)
assert Tout.shape==(1801,21)
