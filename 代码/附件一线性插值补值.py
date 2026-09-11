"""用相邻原始采样点之间的分段线性插值补全附件一。"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

data_dir = Path(__file__).resolve().parent.parent / "数据"
raw_path = data_dir / "附件1_原始数据.xlsx"
out_path = data_dir / "附件一线性插值.xlsx"
raw = pd.read_excel(raw_path, sheet_name="Sheet1")
raw = raw.loc[raw["时间"].between(0, 1800), ["时间", "温度", "水分浓度"]].sort_values("时间").reset_index(drop=True)
if raw.isna().any().any() or raw["时间"].duplicated().any() or raw.iloc[0, 0] != 0 or raw.iloc[-1, 0] != 1800:
    raise ValueError("附件一在0~1800 s内存在缺失、重复或范围不完整。")
t_raw = raw["时间"].to_numpy(float)
t = np.arange(0, 1801, 1)
temperature = np.interp(t, t_raw, raw["温度"].to_numpy(float))
moisture = np.interp(t, t_raw, raw["水分浓度"].to_numpy(float))
is_raw = np.isin(t, t_raw)
result = pd.DataFrame({"时间/s": t, "烘房温度/°C": temperature,
                       "烘房水分浓度/(kg/kg)": moisture,
                       "数据来源": np.where(is_raw, "附件原始值", "相邻点线性插值")})
with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
    result.to_excel(writer, sheet_name="线性插值", index=False)
    ws = writer.book["线性插值"]
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"
    for col, width in zip("ABCD", [13, 20, 29, 20]): ws.column_dimensions[col].width = width
    edge = Side(style="thin", color="000000")
    for row in ws.iter_rows():
        for cell in row:
            cell.fill = PatternFill("solid", fgColor="FFFFFF")
            cell.font = Font(name="宋体", size=10, bold=cell.row == 1, color="000000")
            cell.border = Border(left=edge, right=edge, top=edge, bottom=edge)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if isinstance(cell.value, float): cell.number_format = "0.0000"
assert len(result) == 1801 and np.allclose(result.loc[is_raw, "烘房温度/°C"], raw["温度"])
assert np.allclose(result.loc[is_raw, "烘房水分浓度/(kg/kg)"], raw["水分浓度"])
