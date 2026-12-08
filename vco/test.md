根据报错信息和你的 `vco.scs` 网表，这两个错误本质是同一类问题：

| 错误 | 含义 |
|------|------|
| `SPCRTRF-15050` | `out3` 与 `out3n` 差分摆幅太小，PSS 无法识别振荡周期 |
| `SPCRTRF-15024` | PSS 失败后的连带错误，pnoise 无法继续 |

**结论：电路在当前参数/PVT 下没有可靠起振，或振荡极弱。** 下面按“电路本身原因”和“仿真设置原因”分开说明。

---

## 一、这个电路为什么容易出这个问题？

你的 VCO 是 **差分门控环形振荡器（GRO）**，起振需要同时满足：

1. 环形反馈 **环路增益 > 1**
2. 各级 **延迟合适**
3. **复位脉冲 R** 能把电路从亚稳态拉出来
4. **Tune 单元** 在偏置点下提供合适负载，而不是把输出“压死”

任意一环不满足，`V(out3,out3n)` 就会接近 0，PSS 就会报 15050。

---

## 二、电路/参数层面的主要原因

### 1. Tune 单元尺寸不合理（最常见）

`Tune` 子电路有 7 组管子（NM4–NM7、PM3–PM5），是调频核心，也是优化时自由度最大的部分：

```45:116:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
subckt Tune EN_VCO Tune VDD VSS Vi Vo
    ...
ends Tune
```

优化时 Tune 管 W 可达 4–15 µm，NF 可达 8–20（见 `generate_vco.py`）。容易出现：

| 情况 | 后果 |
|------|------|
| W/NF 过大 | 输出节点负载过重 → 摆幅塌缩 → 不起振 |
| W/NF 过小 | 调谐作用弱、延迟失衡 → 环路增益不足 |
| NMOS/PMOS 比例失调 | Tune 偏置点偏离 → 支路被钳在固定电平 |

`vc=0.9V` 是固定值，若晶体管尺寸偏离设计点，0.9 V 可能落在“停振区”。

---

### 2. 反相器 INUHDV3 的 NMOS/PMOS 不匹配

每个 GRO 单元有 2 个反相器：

```18:38:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
subckt INUHDV3 I VDD VSS ZN
    MM12 (ZN I VSS VSS) nch ...
    MM13 (ZN I VDD VDD) pch ...
ends INUHDV3
```

- NMOS（Grp2）与 PMOS（Grp1）分别优化
- 在 **SS 角 + 低 VDD** 下，PMOS 更弱，高低电平摆不到满幅
- 摆幅不足 → 后级 NAND 进不了正确逻辑区 → 环振断裂

---

### 3. NAND 门 CLKNAND2UHDV2 尺寸导致逻辑失效

GRO 的反馈靠交叉耦合 NAND 完成：

```169:176:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
    I19 (Vo\+ VDD VDD VSS Vo\-) CLKNAND2UHDV2
    I18 (Vo\- R VDD VSS Vo\+) CLKNAND2UHDV2
```

- 默认 NMOS 较窄（`w12=900n`, `w13=900n`）
- PMOS 较宽（`w10=w11=1.6u`）

若优化后：

- 下拉太弱 → 高电平撤不掉，输出锁死
- 上拉太强配合窄 NMOS → 翻转延迟极大，环路相位条件不满足

复位后电路会停在某个 DC 点，而不是持续振荡。

---

### 4. 复位信号 R 与环路配合不好

```201:201:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
V1 (R 0) vsource type=pwl wave=[ 10n 0 10.1n 1.8 ]
```

- `t < 10ns`：`R=0`，NAND 被强制拉出初始状态
- `t > 10ns`：`R=1.8`，进入自由振荡

若环路增益不足，复位释放后会 **起振一下又死掉**，或直接 **从未起振**。PSS 在稳态看 `out3/out3n`，摆幅仍接近 0 就会报错。

---

### 5. PVT 角落下偏置不一致（你项目里尤其要注意）

`pvtf_vco.py` 只改了 `V0`（VDD），**没有** 随 PVT 调整 `EN_VCO` 和 `Tune`：

```197:201:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
V6 (EN_VCO 0) vsource dc=1.8 type=dc
V4 (Tune 0) vsource dc=vc type=dc
V0 (VDD 0) vsource dc=1.8 type=dc
```

| PVT 条件 | 问题 |
|----------|------|
| VDD=1.6V（低电压角） | EN_VCO 仍 1.8V，可能异常；Tune=0.9V 也不再是最佳调谐点 |
| SS 角 | MOS 更慢更弱，同样尺寸更难起振 |
| 低温 -40°C | 阈值升高，起振更困难 |

这能解释为什么 **同样一组 W/L/NF，在 TT/27°C/1.8V 能振，在 SS/1.6V/-40°C 就报 15050**。

---

### 6. 振荡频率偏离 PSS 预设值

```209:210:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
pss  (  out3  out3n  )  pss  fund=5.761G  harms=10
+    errpreset=liberal  tstab=100n  oscic=lin  annotate=status
```

`fund=5.761G` 是写死的。优化后实际频率若偏到 3 GHz 或 8 GHz，PSS 可能：

- 锁不到正确基频
- 误判为“无周期信号”

这在 RL/随机搜参时很常见，不一定是“完全没振”，也可能是 **频率差太远导致 PSS 失败**。

---

## 三、仿真设置层面的原因

### 1. 瞬态时间与 PSS 稳定时间不匹配

```206:210:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
tran tran stop=50n ...
pss  ... tstab=100n  oscic=lin
```

- `tran` 只跑到 50 ns
- PSS 要求稳定 100 ns，且 `oscic=lin` 依赖瞬态初值

对 ~5.76 GHz（周期约 0.17 ns）通常够用，但若 **起振慢** 或 **频率很低**，50 ns 的瞬态可能没给足起振时间。

### 2. 输出保存不完整（影响后处理，不直接导致 15050）

```220:220:c:\Users\ESTwe\Desktop\26.2project\good_model\our\vco\vco.scs
save V0:p out1 out1n 
```

`out3/out3n` 没存进 tran，但不影响 PSS 探针；主要影响你用 tran 波形判断起振。

---

## 四、结合你的优化流程：为什么 RL 搜参时特别容易遇到

从 `generate_vco.py` 和 `pvtf_vco.py` 看：

- 39 维参数（13 组 W/L/NF）随机探索
- PSS 失败时指标提取为 0，`Calculate_vco_performance` 不会崩溃
- 大量“坏点”是预期现象

**典型死区组合：**

1. Tune NF 很大 + SS 角 → 负载过大，停振  
2. NAND NMOS 过窄 + FF 角高速但摆幅不足 → 逻辑失效  
3. 反相器 PMOS/NMOS 严重失配 → 差分两支路不对称，一侧先锁死  
4. 实际频率远离 5.761 GHz → PSS 报 15050  

---

## 五、建议排查顺序

**第一步：看 tran 波形（最重要）**

打开 `out3`、`out3n`（或差分 `out3-out3n`）：

| 波形特征 | 说明 |
|----------|------|
| 两条线几乎重合、无交流 | 完全未起振 |
| 10 ns 后有小幅抖动后消失 | 启动失败 |
| 有振荡但摆幅 < 几十 mV | 弱振荡，PSS 检测不到 |
| 摆幅正常（几百 mV 以上） | 更可能是 `fund` 设错 |

**第二步：固定已知好参数，扫 PVT**

用 `pvtf_vco.py` 里那组参考参数，逐个角仿真，看是否只在 SS/低 VDD 失败。

**第三步：检查偏置是否随 VDD 缩放**

建议让 `EN_VCO` 跟随 VDD，`Tune` 按 VDD 比例调整（例如 `vc = 0.5*VDD`）。

**第四步：PSS 设置**

- 若频率会变：用 `fund=auto` 或先用 tran 估频再设 `fund`
- 起振慢时：增大 `tstab`，延长 `tran stop`

---

## 六、简要对照表

| 可能原因 | 对应模块 | 典型触发场景 |
|----------|----------|--------------|
| Tune 负载过大/偏置错误 | `Tune` 子电路 | 大 W、大 NF + 固定 vc=0.9V |
| 环路增益不足 | 反相器 + NAND | SS 角、低 VDD |
| 复位后锁死 | NAND + R | NAND 尺寸失衡 |
| 频率偏离预设 | PSS `fund=5.761G` | 优化后尺寸变化 |
| 偏置不随 PVT 变 | V6、V4 固定 | VDD=1.6V 时 EN_VCO 仍 1.8V |
| 瞬态时间不足 | tran 50n vs tstab 100n | 慢起振参数组 |

---

**一句话总结：** 这个报错说明 `out3/out3n` 没有形成足够大的差分振荡；对你这个 GRO-VCO，最常见是 **Tune 单元尺寸过激导致停振/弱振**，其次是 **NAND/反相器失配、PVT 偏置未跟随 VDD、PSS 基频设死**。在 RL 优化中大量出现属于正常，关键是区分“真停振”还是“频率偏离导致 PSS 失败”。

如果你愿意，我可以根据你某次失败仿真的 `spectre.out` 日志，帮你判断具体是哪一种。