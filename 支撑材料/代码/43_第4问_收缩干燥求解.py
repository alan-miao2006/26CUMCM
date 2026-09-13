"""第四问：按《公式.docx》的收缩模型求解烘干时长。

输入：../数据/附件2_原始半径数据.xlsx、第2问_烘房条件拟合结果.xlsx。
依赖：numpy、pandas、scipy、matplotlib、openpyxl；表格导出可选Node.js和
@oai/artifact-tool（通过NODE_EXE、ARTIFACT_MODULE_DIR指定）。
运行：python 第4问_收缩干燥求解.py
输出：../数据/result4.xlsx、第4问_计算结果.xlsx、四张300 dpi结果图。
普通Python环境未配置Artifact Tool时，使用pandas保存同样的数值表格。
"""

# 1 导入库
from pathlib import Path
import json
import os
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, brentq
from scipy.sparse import diags, bmat

# 2 输入数据
DATA = Path(__file__).resolve().parent.parent / "数据"
RADIUS_PATH = DATA / "附件2_原始半径数据.xlsx"
FIT_PATH = DATA / "第2问_烘房条件拟合结果.xlsx"

# 3 模型参数、初值、误差限及网格
h, beta = 25.0, 8e-7
K0, G0 = 301.15, 2.55         # 温度K，干基含水率kg/kg
G_LIMIT = 0.15
T_MAX = 7 * 86400.0          # 最大积分时间7 d，达到上限仍未达标则报错
TIME_TOL = 0.001             # 临界时刻定位误差限，s
R_COEF = [1.2, 0.63597, 5.98267e-5, 0.16410, 2.42743e-4]
# 上述半径公式原样沿用用户文档，单位cm和s；R(0)=2.00007 cm为系数舍入所致。
GRID_CASES = [(100, 2e-7, 60), (200, 2e-7, 60), (400, 2e-7, 60),
              (400, 2e-8, 30)]
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 10, "savefig.dpi": 300})


# 4 半径、边界、物性及归一化空间离散
def radius(t, mode="文档双指数"):
    if mode == "不收缩对照":
        return np.zeros_like(np.asarray(t)) + 0.02
    a, b, c, d, e = R_COEF
    return (a + b * np.exp(-c * np.asarray(t)) + d * np.exp(-e * np.asarray(t))) / 100


def read_boundary():
    points = pd.read_excel(FIT_PATH, sheet_name="临界点判定").set_index("变量")
    params = pd.read_excel(FIT_PATH, sheet_name="完整精度参数")
    out = {}
    for name in ["温度", "水分浓度"]:
        p = params[(params["变量"] == name) & (params["模型"] == "三次函数")]
        p = p.set_index("参数").loc[list("abcd"), "参数值"].to_numpy(float)
        out[name] = (float(points.loc[name, "临界时间/s"]),
                     float(points.loc[name, "稳定值"]), p)
    return out


def air(t, entry):
    cutoff, stable, p = entry
    return stable if t > cutoff else float(np.polyval(p, t / 3600))


def properties(K, G):
    if np.min(G) <= 0 or np.min(K) <= 0:
        raise ValueError("物性公式要求K>0、G>0，不能截断无效状态。")
    rho = 760 + 90 * G
    cp = 1850 + 2150 * G / (G + 1)
    k = 0.12 + 0.20 * G / (G + 1)
    D = 4.2e-4 * np.exp(-0.30 / G) * np.exp(-3850 / K)
    return rho, cp, k, D


def geometry(n):
    # 表面加密解析初始扩散薄层；包括中心和移动表面两个端点。
    u = np.linspace(0, 1, n + 1)
    x = 1 - (1-u)**2
    f = (x[1:] + x[:-1]) / 2
    V = (np.r_[f, 1]**2 - np.r_[0, f]**2) / 2
    return x, f, V


def solve(boundary, n=200, rtol=2e-7, max_step=60, mode="文档双指数"):
    x, f, V = geometry(n)
    m = len(x)

    def rhs(t, y):
        K, G = y[:m], y[m:2*m]
        R = radius(t, mode)
        rho, cp, k, D = properties(K, G)
        Ta = air(t, boundary["温度"]) + 273.15
        Ca = air(t, boundary["水分浓度"])
        # 归一化坐标随材料运动，文档中的物质导数与坐标运动项抵消。
        # 面通量保留k、D在散度内，中心面面积为0，自然满足对称条件。
        ft = np.zeros(m+1)
        fc = np.zeros(m+1)
        ft[1:m] = f * (k[:-1]+k[1:])/2 * np.diff(K)/np.diff(x)
        fc[1:m] = f * (D[:-1]+D[1:])/2 * np.diff(G)/np.diff(x)
        ft[-1] = -R * h * (K[-1]-Ta)
        fc[-1] = -R * beta * (G[-1]-Ca)
        dK = np.diff(ft)/(R**2 * V * rho * cp)
        dG = np.diff(fc)/(R**2 * V)
        # 文档归一化水分方程的积分平衡；不将它冒充真实干物质质量守恒。
        dq = beta * (G[-1]-Ca)/R
        return np.r_[dK, dG, dq]

    tri = diags([np.ones(m-1), np.ones(m), np.ones(m-1)], [-1, 0, 1], format="csr")
    sparse = bmat([[tri, tri, None], [tri, tri, None],
                   [None, np.ones((1,m)), np.ones((1,1))]], format="csr")
    y = np.r_[np.full(m, K0), np.full(m, G0), 0.0]
    def stop(t, y):
        return np.max(y[m:2*m]) - 0.145
    stop.terminal = True
    stop.direction = -1
    pieces = []
    left = 0.0
    start = perf_counter()
    for right in sorted({boundary["温度"][0], boundary["水分浓度"][0], T_MAX}):
        sol = solve_ivp(rhs, (left, right), y, method="BDF", rtol=rtol,
                        atol=np.r_[np.full(m, rtol*0.1), np.full(m, rtol*0.001), rtol*0.001],
                        jac_sparsity=sparse, max_step=max_step, dense_output=True, events=stop)
        if not sol.success:
            raise RuntimeError(sol.message)
        pieces.append(sol)
        check = np.max(sol.y[m:2*m], axis=0)
        found = np.flatnonzero(check < G_LIMIT)
        if len(found):
            j = int(found[0])
            bracket = (sol.t[j-1], sol.t[j])
            root = brentq(lambda t: np.max(sol.sol(t)[m:2*m])-G_LIMIT,
                          *bracket, xtol=TIME_TOL)
            break
        y, left = sol.y[:,-1], right
    else:
        raise RuntimeError("达到最大计算时间仍未满足烘干要求。")

    def evaluate(t):
        ts = np.atleast_1d(t).astype(float)
        out = np.empty((2*m+1, len(ts)))
        for i, ti in enumerate(ts):
            p = next(p for p in pieces if p.t[0]-1e-8 <= ti <= p.t[-1]+1e-8)
            out[:,i] = p.sol(ti)
        return out

    # 结果仅取首次达标附近，但积分可继续至T_MAX，用于同一连续解定位。
    end_grid = np.ceil(root/60)*60
    times = np.r_[np.arange(0, end_grid+1, 60), root]
    vals = evaluate(times)
    K, G = vals[:m], vals[m:2*m]
    residual = np.max(np.abs(V@G - V.sum()*G0 + vals[-1]))/(V.sum()*G0)
    assert np.isfinite(vals).all() and G.min() > 0
    assert np.max(evaluate(end_grid)[m:2*m]) < G_LIMIT
    assert np.max(evaluate(end_grid-60)[m:2*m]) >= G_LIMIT
    check = {"方案": mode, "内部区间数": n, "相对误差限": rtol,
             "最大时间步长/s": max_step, "临界时间/s": root, "临界时间/h": root/3600,
             "首次60秒网格达标/s": end_grid, "积分平衡相对残差": residual,
             "最小水分浓度": float(G.min()), "温度下限/K": float(K.min()),
             "温度上限/K": float(K.max()), "计算用时/s": perf_counter()-start}
    print(json.dumps(check, ensure_ascii=False), flush=True)
    return {"x": x, "V": V, "evaluate": evaluate, "root": root, "end": end_grid,
            "check": check, "mode": mode}


def sample(result, times, distances):
    vals = result["evaluate"](times)
    m = len(result["x"])
    rows = []
    for i, t in enumerate(times):
        R = float(radius(t, result["mode"]))*100
        G = vals[m:2*m, i]
        row = [float(np.interp(r/R, result["x"], G)) if r <= R+1e-10 else None
               for r in distances]
        rows.append([float(t), *row, float(G[-1])])
    return rows


# 5 拟合比较、耦合求解及网格检查
def main():
    raw = pd.read_excel(RADIUS_PATH)
    t, r = raw.iloc[:,0].to_numpy(float), raw.iloc[:,1].to_numpy(float)
    if len(t) != len(np.unique(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("半径数据时间必须唯一且递增。")
    single = lambda t, y_inf, y0, k: y_inf + (y0-y_inf)*np.exp(-k*t)
    double = lambda t, A1, k1, A2, k2: 1.2 + A1*np.exp(-k1*t) + A2*np.exp(-k2*t)
    p1, _ = curve_fit(single, t, r, p0=[1.2,2,7e-5],
                      bounds=([0,0,0],[2,3,1]), maxfev=10000, x_scale="jac")
    p2, _ = curve_fit(double, t, r, p0=[.63597,5.98267e-5,.16410,2.42743e-4],
                      bounds=([0,0,0,0],[2,1,2,1]), maxfev=50000, xtol=1e-13,
                      ftol=1e-13, gtol=1e-13, x_scale="jac")
    preds = [single(t,*p1), double(t,*p2), radius(t)*100]
    names = ["单指数复核", "双指数复核", "文档双指数实际采用"]
    fit_rows = []
    for name, pred in zip(names,preds):
        fit_rows.append([name,1-np.sum((pred-r)**2)/np.sum((r-r.mean())**2),
                         float(np.sqrt(np.mean((pred-r)**2))), float(np.max(abs(pred-r)))])
    boundary = read_boundary()
    runs = [solve(boundary,*case) for case in GRID_CASES]
    result = runs[-1]
    control = solve(boundary,200,2e-8,60,"不收缩对照")
    root, end = result["root"], result["end"]
    times = np.arange(60,end+1,60)
    cols = np.round(np.arange(21)/10,1)
    complete = sample(result,times,cols)
    paper_times = np.r_[np.arange(21600,root,21600),root]
    paper = sample(result,paper_times,[0,.5,1,1.5,2])
    paper = [[row[0]/3600,*row[1:],float(radius(row[0]))*100] for row in paper]
    plot_times = np.r_[np.arange(0,end,60),root,end]
    plot_times.sort()
    vals = result["evaluate"](plot_times)
    m = len(result["x"])
    trend = [[float(t),float(radius(t))*100,float(vals[m,i]),float(vals[2*m-1,i]),
              float(result["V"]@vals[m:2*m,i]/result["V"].sum()),
              float(vals[0,i]-273.15),float(vals[m-1,i]-273.15)] for i,t in enumerate(plot_times)]
    stats = [[k,v] for k,v in result["check"].items()]
    stats += [["临界时刻半径/cm",float(radius(root))*100],
              ["不收缩对照临界时间/h",control["root"]/3600],
              ["相同附录4参数下时长缩短比例",1-root/control["root"]],
              ["距72小时观测上限/h",72-root/3600],
              ["网格加密200到400时长变化/s",runs[2]["root"]-runs[1]["root"]],
              ["收紧积分误差后时长变化/s",runs[3]["root"]-runs[2]["root"]]]
    surface_time = brentq(lambda t: float(result["evaluate"](t)[2*m-1,0])-G_LIMIT,0,root,xtol=TIME_TOL)
    radial_violation = max(0.0,float(np.max(np.diff(vals[m:2*m],axis=0))))
    if radial_violation > 1e-7:
        raise RuntimeError("径向单调性检查失败，中心可能不是最大含水率位置。")
    stats += [["表面首次达到阈值/h",surface_time/3600],
              ["60秒采样径向单调性最大偏差",radial_violation]]

    # 6 输出核心数值；7 保存结果与绘图数据
    print("表6", json.dumps(paper,ensure_ascii=False),flush=True)
    matrices = {
        "result4.xlsx": {"Sheet1": [["时间\\到药材中心的距离",*cols.tolist(),"药材表面"],
                                         *[[row[0],*[round(v,4) if v is not None else None for v in row[1:]]] for row in complete]]},
        "第4问_计算结果.xlsx": {
            "主要结果": [["指标","数值"],*stats],
            "表6": [["时间/h",0,.5,1,1.5,2,"药材表面","半径/cm"],*paper],
            "数值检查": [list(result["check"]),*[list(v["check"].values()) for v in [*runs,control]]],
            "拟合比较": [["模型","R²","RMSE/cm","最大绝对残差/cm"],*fit_rows,
                      ["文档半径参数","数值",None,None],*[ [f"系数{i+1}",v,None,None] for i,v in enumerate(R_COEF)],
                      *[[name,float(v),None,None] for name,v in zip(["单指数y∞/cm","单指数y0/cm","单指数k/s^-1"],p1)],
                      *[[f"双指数复核参数{i+1}",float(v),None,None] for i,v in enumerate(p2)]],
            "半径绘图数据": [["时间/s","观测半径/cm",*names],
                       *np.column_stack([t,r,*preds]).tolist()],
            "干燥绘图数据": [["时间/s","半径/cm","中心水分/(kg/kg)","表面水分/(kg/kg)",
                        "归一化面积平均水分/(kg/kg)","中心温度/°C","表面温度/°C"],*trend],
            "终点核对": [["时间/s","最大水分浓度/(kg/kg)","是否严格低于0.15"],
                         *[[tt,float(np.max(result["evaluate"](tt)[m:2*m])),
                            ("临界等值" if tt==root else bool(np.max(result["evaluate"](tt)[m:2*m])<G_LIMIT))]
                            for tt in [end-60,root,end]]],
            "输入与口径": [["项目","说明"],
                         ["模型来源","公式.docx第四问，半径系数按文档原值使用"],
                         ["半径输入",RADIUS_PATH.name],["热空气边界输入",FIT_PATH.name],
                         ["时间起点","烘干开始；第四问从K=301.15 K、G=2.55重新求解"],
                         ["物性","题目附录4；h=25 W/(m²·K)，beta=8e-7 m/s"],
                         ["空间输出","固定实际距离0至2 cm，每0.1 cm；超出当时半径的单元格留空"],
                         ["表面列","移动表面x=1处数值，不代表固定2 cm位置"],
                         ["精度","result4四位小数；汇总保留完整精度并按四位小数显示"],
                         ["重算方式","运行第4问_收缩干燥求解.py，Excel为数值解快照"],
                         ["初始半径舍入","文档R(0)=2.00007 cm，与题目2 cm差0.00007 cm"],
                         ["模型适用限制","均匀径向收缩，忽略轴向传递、潜热和收缩力学；未另行强制干物质质量守恒"]]}}
    profile_rows = []
    for tt in paper_times:
        gg = result["evaluate"](tt)[m:2*m,0]
        profile_rows.extend([[float(tt),float(xx),float(xx*radius(tt)*100),float(g)]
                             for xx,g in zip(result["x"],gg)])
    matrices["第4问_计算结果.xlsx"]["断面绘图数据"] = [["时间/s","x","实际距离/cm","水分浓度/(kg/kg)"],*profile_rows]
    comparison_rows = []
    for rr in [result,control]:
        tt = np.linspace(0,rr["root"],600)
        gg = rr["evaluate"](tt)[len(rr["x"])]
        comparison_rows.extend([[rr["mode"],float(ti),float(gi)] for ti,gi in zip(tt,gg)])
    matrices["第4问_计算结果.xlsx"]["对照绘图数据"] = [["方案","时间/s","中心水分/(kg/kg)"],*comparison_rows]
    node = os.environ.get("NODE_EXE")
    if node and os.environ.get("ARTIFACT_MODULE_DIR"):
        with tempfile.TemporaryDirectory(prefix="q4_export_") as tmp:
            payload = Path(tmp)/"tables.json"
            payload.write_text(json.dumps(matrices,ensure_ascii=False,allow_nan=False),encoding="utf-8")
            subprocess.run([node,str(Path(__file__).with_name("第4问_表格导出.mjs")),
                            str(payload),str(DATA)],check=True)
    else:
        # 普通科学计算环境的兼容导出，不依赖Codex专用运行时。
        for name,sheets in matrices.items():
            with pd.ExcelWriter(DATA/name,engine="openpyxl") as writer:
                for sheet,matrix in sheets.items():
                    pd.DataFrame(matrix[1:],columns=matrix[0]).to_excel(writer,sheet_name=sheet,index=False)
                    ws = writer.sheets[sheet]
                    ws.freeze_panes = "B2"
                    for row in ws.iter_rows(min_row=2):
                        for cell in row:
                            if isinstance(cell.value,float):
                                cell.number_format = "0.0000"
    # 保存所有断面曲线的绘图数据，直接包含在计算结果表中。
    draw(result,control,t,r,preds,paper_times,plot_times,vals)


# 8 绘图：图内不设标题
def draw(result, control, t, r, preds, paper_times, plot_times, vals):
    fig,ax = plt.subplots(figsize=(7,4),layout="constrained")
    ax.scatter(t/3600,r,s=12,color="#555555",label="附件2观测")
    ax.plot(t/3600,preds[0],color="#B65042",ls="--",label="单指数拟合")
    ax.plot(t/3600,preds[2],color="#237A78",label="文档双指数")
    ax.set(xlabel="时间 / h",ylabel="半径 / cm")
    ax.legend(frameon=False);ax.grid(alpha=.18)
    plt.close(fig)
    m = len(result["x"])
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for y,label,color in [(vals[m],"中心","#237A78"),(vals[2*m-1],"表面","#B65042")]:
        axes[0].plot(plot_times/3600,y,label=label,color=color)
    axes[0].axhline(G_LIMIT,color="#444444",ls="--",lw=1,label="达标阈值0.15")
    axes[0].set(xlabel="时间 / h",ylabel="水分浓度 / (kg/kg)")
    for i,label,color in [(0,"中心","#237A78"),(m-1,"表面","#B65042")]:
        axes[1].plot(plot_times/3600,vals[i]-273.15,label=label,color=color)
    axes[1].set(xlabel="时间 / h",ylabel="温度 / °C",xlim=(0,6))
    for ax in axes:ax.legend(frameon=False);ax.grid(alpha=.18)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4.5),layout="constrained")
    for tt in paper_times:
        G = result["evaluate"](tt)[m:2*m,0]
        label = f"{tt/3600:.2f} h" + ("（临界）" if tt==result["root"] else "")
        ax.plot(result["x"]*radius(tt)*100,G,label=label)
    ax.axhline(G_LIMIT,color="#555555",ls="--",lw=1)
    ax.set(xlabel="到药材中心的实际距离 / cm",ylabel="水分浓度 / (kg/kg)")
    ax.legend(frameon=False,ncols=2,fontsize=8);ax.grid(alpha=.18)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(7,4),layout="constrained")
    for rr,label,color in [(result,"收缩模型","#237A78"),(control,"固定半径2 cm对照","#B65042")]:
        tt = np.linspace(0,rr["root"],600)
        yy = rr["evaluate"](tt)[len(rr["x"])]
        ax.plot(tt/3600,yy,label=f"{label}（{rr['root']/3600:.2f} h）",color=color)
        ax.scatter([rr["root"]/3600],[G_LIMIT],s=28,color=color)
    ax.axhline(G_LIMIT,color="#444444",ls="--",lw=1,label="达标阈值0.15")
    ax.set(xlabel="时间 / h",ylabel="中心水分浓度 / (kg/kg)")
    ax.legend(frameon=False);ax.grid(alpha=.18)
    plt.close(fig)


if __name__ == "__main__":
    main()
