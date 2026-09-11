from pathlib import Path
import sys, numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import importlib.util
p=Path(__file__).parent/'第2问_传热传质方程求解.py'; spec=importlib.util.spec_from_file_location('q2',p); q2=importlib.util.module_from_spec(spec); spec.loader.exec_module(q2)
from scipy.linalg import solve_banded
from openpyxl import load_workbook
from openpyxl.styles import Font,Border,Side,Alignment,PatternFill
from openpyxl.utils import get_column_letter
DATA=Path(__file__).resolve().parent.parent/'数据'; out=DATA/'result3.xlsx'
q2.TOL_T,q2.TOL_C=1e-9,1e-10
# 读取3 h末状态
T0=pd.read_excel(DATA/'result2.xlsx',sheet_name='温度').iloc[-1,1:].to_numpy(float)
initial_c=pd.read_excel(DATA/'result2.xlsx',sheet_name='水分浓度')
C0=initial_c.iloc[-1,1:].to_numpy(float)
R=q2.R; dr=.001; dt=60.; geo=q2.geometry(dr); r=geo[0]; idx=np.arange(len(r)); T=np.interp(r,np.linspace(0,R,21),T0); C=np.interp(r,np.linspace(0,R,21),C0)
rowsT=[(10800,T.copy())]; rowsC=[(10800,C.copy())]; maxrows=[(10800,float(C.max()))]; t=10800
while C.max()>0.15 and t<300000:
 opT,opC=q2.operators(T,C,geo); rhsT=T+dt*q2.product(opT,T,50)/2; rhsC=C+dt*q2.product(opC,C,.05)/2; nt,nc=T.copy(),C.copy()
 for _ in range(50):
  a,b=q2.operators(nt,nc,geo); xt=q2.implicit_step(a,rhsT,dt,50); xc=q2.implicit_step(b,rhsC,dt,.05)
  e=max(np.max(abs(xt-nt)),np.max(abs(xc-nc))); nt,nc=xt,xc
  if e<1e-9: break
 else:
  raise RuntimeError(f't={t+dt:g} s时Picard迭代未收敛。')
 T,C=nt,nc; t+=dt
 rowsT.append((t,T.copy())); rowsC.append((t,C.copy()))
 maxrows.append((t,float(C.max())))
crit=t
if C.max()>0.15:
 raise RuntimeError('达到最大计算时长仍未烘干。')
# 输出按烘干开始计时，先接入第二问60~10800 s，再接续恒温阶段。
# 输入模板：../数据/附件3_result3模板.xlsx；依赖numpy、pandas、scipy、openpyxl。
wb=load_workbook(DATA/'附件3_result3模板.xlsx'); ws=wb.active
title=ws.cell(1,1).value
ws.delete_rows(1,ws.max_row)
edge=Side(style='thin',color='000000'); ws.append([title]+[round(i/10,1) for i in range(21)])
if not np.allclose(initial_c.columns[1:].to_numpy(float),np.arange(21)/10):
 raise ValueError('第二问水分浓度的径向列不符合0.1 cm间隔。')
for tt in range(60,10801,60):
 selected=initial_c.loc[initial_c.iloc[:,0]==tt].iloc[:,1:]
 if len(selected)!=1:
  raise ValueError(f'第二问缺少或重复时间{tt} s的数据。')
 ws.append([tt]+[round(float(v),4) for v in selected.iloc[0]])
for tt,a in rowsC[1:]:
 vals=np.interp(np.arange(21)*.001,r,a); ws.append([int(tt)]+[round(float(v),4) for v in vals])
for row in ws.iter_rows():
 for c in row:
  c.border=Border(left=edge,right=edge,top=edge,bottom=edge)
  c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
  c.font=Font(name='宋体',size=11,color='000000',bold=c.row==1)
  c.fill=PatternFill('solid',fgColor='FFFFFF')
  c.number_format='0.0000' if c.row>1 and c.column>1 else 'General'
ws.column_dimensions['A'].width=28
for j in range(2,23): ws.column_dimensions[get_column_letter(j)].width=11
ws.row_dimensions[1].height=32
ws.freeze_panes='B2'
ws.sheet_view.showGridLines=False
assert wb.sheetnames==['Sheet1'] and ws.cell(2,1).value==60
assert [ws.cell(i,1).value for i in range(2,ws.max_row+1)]==list(range(60,int(t)+1,60))
wb.save(out)
v=Path(__file__).resolve().parents[2]/'验证第一问答案'/'数据'; v.mkdir(parents=True,exist_ok=True); (v/'result3.xlsx').write_bytes(out.read_bytes())
print('critical',crit,'s')



