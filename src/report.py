# Physics check report from benchmark JSON + run telemetry. usage: python report.py validate.json run_dir out.md
import sys, json
V = json.load(open(sys.argv[1]))
rd = sys.argv[2]
T = json.load(open(rd + '/telemetry.json'))
I = json.load(open(rd + '/init.json'))
a, un = I['args'], I['units']
mx = lambda k: max(r[k] for r in T)
amx = lambda k: max(abs(r[k]) for r in T)
pk = max(T, key=lambda r: r['Tmax_keV'])
pdm = max(r['Pdrive_W_per_m'] for r in T)
TQ = [r for r in T if r['Pdrive_W_per_m'] >= 0.02 * pdm]
pq = max(TQ, key=lambda r: r['Q'])
L = []
p = L.append
p(f"# 物理校验报告（帧 {T[0]['f']}–{T[-1]['f']}，共 {len(T)} 帧）\n")
p("## 模型")
p("- 方程：二维平面可压缩电阻 MHD（γ=5/3，面内 u、B），有限体积 HLL + MUSCL(MC) + SSP-RK2，Dedner GLM 散度清理（守恒形式，ψ 阻尼 α=0.4），"
  "Spitzer 电阻 η(T)=5.2e-5·lnΛ/T_eV^1.5 Ω·m（lnΛ=10）以面通量形式加入（ohmic 加热自动计入总能）。周期边界。")
p("- 源项（算子分裂）：D-T 反应率 n_D n_T⟨σv⟩，⟨σv⟩ 用 Bosch–Hale (1992) 参数化；α 粒子 3.52 MeV 按高斯核（σ=%.2f mm，近似 α 射程）沉积；"
  "中子 14.06 MeV 逸出；轫致辐射 5.35e-37 n_e² √T_keV W/m³；第三维端损失：内能以 τ_E 弛豫到冷燃料温度，密度/动量以 τ_N 补料弛豫到 n0；"
  "外加加热功率密度 q0 × 当帧 Bad Apple 黑色剪影掩膜（帧间线性插值）。" % a['sig_alpha'])
p(f"- 参数：n0 = {un['n0_m3']:.1e} m⁻³（ρ0 = {un['rho0_g_cc']:.2f} g/cm³），冷燃料 T = {a['Tc']} keV，"
  f"盒子 {a['Lx']:.1f} × {a['Lx']*a['gh']/a['gw']:.1f} mm，网格 {a['gw']}×{a['gh']}（Δx = {I['dx_mm']*1e3:.2f} μm），"
  f"每视频帧物理时间 {a['dtf']*un['t0_s']*1e12:.1f} ps，τ_E = {a['tauE']} 帧，τ_N = {a['tauN']} 帧，"
  f"初始磁场 {a['B0']*un['B_unit_T']/1e3:.0f} kT（剪切多电流片位形），加热 q0 = {I['q0']*un['P_unit_W_m3']:.2e} W/m³。")
p("\n## 单项基准")
bh = V['bosch_hale']
p("- Bosch–Hale ⟨σv⟩ 与原文表：" + "，".join(f"{k} keV {v['rel_err']*100:+.3f}%" for k, v in bh.items()))
p(f"- 理想点火温度（α 加热 = 轫致辐射）：{V['ideal_ignition_keV']:.2f} keV（文献约 4.3 keV）")
ot = V['orszag_tang']
p(f"- Orszag–Tang 涡旋 {ot['N']}²，t=0.5（float64）：质量 {ot['rel_change']['mass']:.1e}、总能 {ot['rel_change']['E']:.1e}、"
  f"动量 {max(abs(ot['rel_change']['mx']), abs(ot['rel_change']['my'])):.1e} 相对变化；归一化 ∇·B 残差 max {ot['divB_norm_max_mean'][0]:.1e} / 均值 {ot['divB_norm_max_mean'][1]:.1e}；NaN {ot['nan']}")
rr = V['resistive_decay']
p(f"- 电阻扩散解析解（B ∝ exp(-Dk²t)）：振幅相对误差 {rr['rel_err']*100:+.2f}%，总能相对变化 {rr['energy_rel_change']:.1e}")
gl = V['glm_cleaning']
p(f"- GLM 清理：人为注入 ∇·B 误差，t=0.8 时归一化残差降到初值的 {gl['reduction']*100:.1f}%")
p("\n## 正片运行（float32，GPU）")
p(f"- NaN：{sum(r['nan'] for r in T)}（全部帧）")
p(f"- 质量收支闭合误差（总质量 − 初值 − 补料项）/初值：max {amx('mass_budget_err'):.1e}")
p(f"- 总能收支闭合误差（总能 − 初值 − Σ源项）/初值：max {amx('energy_budget_err'):.1e}")
p(f"- 归一化 ∇·B 残差（Δx·|∇·B|/|B|）：max {mx('divB_norm_max'):.1e}，均值的最大值 {mx('divB_norm_mean'):.1e}")
p(f"- 峰值离子温度：{pk['Tmax_keV']:.1f} keV = {pk['Tmax_1e8K']:.2f} 亿 K（帧 {pk['f']}）")
p(f"- 磁场最大 {mx('Bmax_T')/1e3:.0f} kT；密度范围 {min(r['rho_min'] for r in T):.2f}–{mx('rho_max'):.1f} n0")
p(f"- 聚变功率峰值 {mx('Pfus_W_per_m'):.2e} W/m（每米纵深）；局部功率密度峰值 {mx('Pfus_peak_W_m3'):.2e} W/m³；"
  f"聚变/加热功率比 Q（仅统计加热功率 ≥ 峰值 2% 的 {len(TQ)} 帧）最大 {pq['Q']:.2f}（帧 {pq['f']}），中位 {sorted(r['Q'] for r in TQ)[len(TQ)//2]:.2f}；其余 {len(T)-len(TQ)} 帧加热功率≈0，画面显示「Q = —」")
b = T[-1]['budget']
p(f"- 末帧累计能量收支（code 单位/mm 纵深）：加热 {b['drive']:.3g}，α {b['alpha']:.3g}，轫致 {b['brems']:.3g}，端损失 {b['endloss']:.3g}，补料 {b['refuel']:.3g}，中子带走 {b['neutron']:.3g}")
p("\n## 局限")
p("- 二维平面模型：第三维用端损失弛豫项近似；单温（Ti=Te）理想气体状态方程，未含简并压、热传导、辐射输运；α 用固定宽度高斯核近似非局域沉积；燃耗不计（补料弛豫）。")
p("- 剪影是外加加热的空间图样（驱动），不是燃料本身的形状；颜色是温度的对数色标，粉紫/蓝白为配色约定，并非辐射转移计算的真实光谱。")
p("- 磁场与功率为该假想参数下的计算值（kT 级场强接近磁化惯性约束实验的压缩场量级上限），不代表任何具体装置。")
open(sys.argv[3], 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
