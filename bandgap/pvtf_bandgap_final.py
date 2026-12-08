

# 文件名: pvtf_bandgap_final.py
import os
import re
import shutil
import time
import uuid
import sys
import numpy as np
import pandas as pd
import itertools
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_HELPER_DIR = "/home/wjfan/Yingbang_test/mymodel/bandgap"
for helper_dir in (BASE_DIR, SERVER_HELPER_DIR):
    if helper_dir not in sys.path:
        sys.path.insert(0, helper_dir)

from psf_utils import PSF
from inform import Error, comment
from shlib import Run

# ================== PVT 映射表 ==================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 2.8, 1: 3.3, 2: 3.2}

# 只保留 27°C -> 15 corners：5(process)*3(vdd)*1(temp)
TEMP_MAP   = {1: 27}

# ================== 路径配置 ==================
# 自动获取脚本所在目录，确保在服务器上能正确找到相对路径
NETLIST_ORIG = "/home/wjfan/Yingbang_test/mymodel/bandgap/bandgap_final.scs"
PROCESS_DIR  = os.path.join(BASE_DIR, "process_bandgap")
TMP_NETLIST  = "/home/wjfan/Yingbang_test/mymodel/bandgap/Temporary_File"   # 仍可保留，但我们会生成唯一文件名
ABS_MODEL    = "/home/wjfan/PDK/T65ANALOG/models/spectre/toplevel.scs"

# 所有并行仿真的工作目录统一放这里（每次仿真再建唯一子目录）
RUNS_DIR = os.path.join(PROCESS_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)

# 仅保留失败仿真目录（成功会清理）
KEEP_FAILED_ONLY = True

# ================== 设计变量边界（xvar: R,K + 14*(w,l,f)） ==================
# 与 generate_initial_bounds_bandgap() 一致：W>=0.4um, L>=0.28um（满足 PDK Lmin）
NUM_TRANSISTORS = 14
FINGER_RANGE = [1, 30]
TOTAL_VAR_DIM_XVAR = 2 + 3 * NUM_TRANSISTORS  # 44


def bounds_xvar():
    """
    返回 xvar 的 (lb, ub, discrete_idxs)。
    xvar = [R, K, w0, l0, f0, ..., w13, l13, f13]
    """
    lb, ub = [], []
    lb.extend([1e2, 1.0])
    ub.extend([5e3, 20.0])
    for _ in range(NUM_TRANSISTORS):
        lb.extend([0.4e-6, 0.28e-6, float(FINGER_RANGE[0])])
        ub.extend([2e-5, 2e-5, float(FINGER_RANGE[1])])
    lb_arr = np.array(lb, dtype=float)
    ub_arr = np.array(ub, dtype=float)
    disc = [4 + 3 * i for i in range(NUM_TRANSISTORS)]
    return lb_arr, ub_arr, disc


def parse_value(s):
    s = str(s).strip().lower()
    if not s or s in ["none", "0"]:
        return "0"
    s = s.strip("'\"")
    match = re.match(r"([+-]?\d*\.?\d+(?:e[+-]?\d+)?)([fpnumkgt]?)$", s)
    if not match:
        return s
    num_str, unit = match.groups()
    num = float(num_str)
    multipliers = {
        "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3,
        "k": 1e3, "meg": 1e6, "g": 1e9
    }
    return f"{num * multipliers.get(unit, 1.0):.15g}"


def replace_parameters_block(lines, param_map):
    new_lines = []
    param_str = " ".join([f"{k}={v}" for k, v in param_map.items()])
    replacement_line = f"parameters {param_str}\n"
    in_params_block = False
    inserted = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("parameters"):
            if not inserted:
                new_lines.append(replacement_line)
                inserted = True
            if stripped.endswith("\\"):
                in_params_block = True
            continue

        if in_params_block:
            if not stripped.endswith("\\"):
                in_params_block = False
            continue

        new_lines.append(line)

    if not inserted:
        new_lines.insert(0, replacement_line)
    return new_lines


def Calculate_amplifier_performance(raw_dir, sim_time):
    """核心数据提取：TC, PM, PSRR, Power（注意顺序）"""
    temp_file = os.path.join(raw_dir, "dc.dc")
    stb_file  = os.path.join(raw_dir, "stb.stb")
    dc_file   = os.path.join(raw_dir, "dc.dc")
    ac_file   = os.path.join(raw_dir, "ac.ac")

    tc_ppm = pm = power_uw = psrr_db = 0.0
    
    # 1) TC（VOUT vs TEMP）
    try:
        data = PSF(temp_file)
        temp = data.get_sweep().abscissa
        vref = data.get_signal("VOUT").ordinate
        v_nom = (np.max(vref) + np.min(vref)) / 2
        tc_ppm = (np.max(vref) - np.min(vref)) / v_nom / (max(temp) - min(temp)) * 1e6
    except:
        pass

    # 2) PM（stb）
    try:
        data = PSF(stb_file)
        freq = data.get_sweep().abscissa
        lg = data.get_signal("loopGain").ordinate
        mag = 20 * np.log10(np.abs(lg) + 1e-20)
        phase = np.angle(lg, deg=True)
        
        # 寻找增益曲线穿越0dB的点
        cross_idx = np.where(np.diff(np.sign(mag)))[0]
        if len(cross_idx) > 0:
            idx = cross_idx[0]
            # 线性插值，精确定位0dB频率点和对应相位
            m1, m2 = mag[idx], mag[idx+1]
            p1, p2 = phase[idx], phase[idx+1]
            
            # 处理卷绕跳变（防止+180到-180之间的跳变导致插值出错）
            if np.abs(p2 - p1) > 180:
                p2 -= 360 * np.sign(p2 - p1)
                
            alpha = -m1 / (m2 - m1)
            exact_phase = p1 + alpha * (p2 - p1)
            
            # 统一相角并计算到不稳定点的距离 (通常PM = 180 + exact_phase 或者直接就是exact_phase)
            exact_phase = (exact_phase + 180) % 360 - 180
            pm = exact_phase if exact_phase > 0 else 180 + exact_phase
        else:
            # 如果没发生穿越(可能增益极低)，退回保守求法
            idx0 = np.argmin(np.abs(mag))
            pm = phase[idx0]
    except:
        pass

    # 3) Power（dc）
    try:
        data = PSF(dc_file)
        i_vdd = 0.0
        for s in ["V2:p", "AVDD:p", "I(VDD)"]:
            if s in data.signals:
                i_vdd = abs(data.get_signal(s).ordinate[0])
                break
        vdd_val = data.get_signal("AVDD").ordinate[0] if "AVDD" in data.signals else 3.0
        power_uw = i_vdd * vdd_val * 1e6
    except:
        pass

    # 4) PSRR @ 100Hz（ac）
    try:
        data = PSF(ac_file)
        freq = data.get_sweep().abscissa
        vout_gain = np.abs(data.get_signal("VOUT").ordinate)
        psrr_curve = -20 * np.log10(vout_gain + 1e-20)
        idx100 = np.argmin(np.abs(freq - 100))
        psrr_db = psrr_curve[idx100]
    except:
        pass

    # 你需要的顺序：
    # return [tc_ppm, pm, psrr_db, power_uw]
    return [tc_ppm, pm, psrr_db, power_uw]


def _make_unique_tag(xyz: str) -> str:
    # 唯一 tag：corner + pid + 微秒时间 + uuid
    return f"{xyz}_pid{os.getpid()}_{int(time.time()*1e6)}_{uuid.uuid4().hex[:8]}"


def pvtf_bandgap_circuit(xyz, wlf_values):
    """
    xyz: e.g. "011" -> process=0(tt), vdd=1(3.3), temp=1(27)
    wlf_values: [VDD_placeholder, R, K, w0, l0, f0, ..., w13, l13, f13]
    """
    x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])

    corner = CORNER_MAP[x]
    vdd = VDD_MAP[y]
    temp = TEMP_MAP.get(z, 27)  # 防御：如果 z 不在表里，默认 27

    vals = [parse_value(v) for v in wlf_values]

    # 参数映射（保持你的bandgap参数名）
    param_map = {
        "AVDD": parse_value(vdd),
        "R": vals[1],
        "K": vals[2],
        "vdc": parse_value(vdd),
    }
    for i in range(14):
        base = 3 + i * 3
        param_map[f"w{i}"], param_map[f"l{i}"], param_map[f"f{i}"] = vals[base], vals[base + 1], vals[base + 2]

    # ================== 关键修改：每次仿真使用唯一工作目录/文件名 ==================
    tag = _make_unique_tag(xyz)

    work_dir = os.path.join(RUNS_DIR, f"job_{tag}")
    raw_dir = os.path.join(work_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    netlist_temp = os.path.join(work_dir, f"netlist_{tag}.scs")
    log_file = os.path.join(work_dir, f"spectre_{tag}.out")

    # 读取并替换网表
    with open(NETLIST_ORIG, "r") as f:
        lines = f.readlines()
    lines = replace_parameters_block(lines, param_map)

    final_lines = []
    for line in lines:
        if "toplevel.scs" in line:
            line = re.sub(r'".*toplevel\.scs"', f'"{ABS_MODEL}"', line)
            line = re.sub(r"section=[a-zA-Z0-9_]+", f"section={corner}", line)
        if "V9 (" in line and "dc=" in line:
            line = re.sub(r"dc=[^ \t\n]+", "dc=AVDD", line)
        if "simulatorOptions" in line:
            line = re.sub(r"temp=[^ \t\n]+", f"temp={temp}", line)
            line = re.sub(r"tnom=[^ \t\n]+", f"tnom={temp}", line)
        final_lines.append(line)

    with open(netlist_temp, "w") as f:
        f.writelines(final_lines)

    # 跑 spectre
    success = True
    try:
        Run(
            ["spectre", "=log", log_file, "-format", "psfascii", netlist_temp, "-raw", raw_dir, "-64"],
            "soEW0",
        )
        perf = Calculate_amplifier_performance(raw_dir, time.time())
    except Exception as e:
        print(f"！！！！报错！！！{tag} 失败原因: {str(e)}")
        perf = [1000, 10, 10, 5000]
        success = False

    # 仅清理成功仿真；失败保留目录用于排查
    if KEEP_FAILED_ONLY and success:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

    return perf


# ================== 下面是并行测试入口（可选） ==================
def run_one_xyz(xyz_str):
    res = pvtf_bandgap_circuit(xyz_str, global_wlf)
    return {
        "XYZ": xyz_str,
        "Corner": CORNER_MAP[int(xyz_str[0])],
        "VDD": VDD_MAP[int(xyz_str[1])],
        "Temp": TEMP_MAP.get(int(xyz_str[2]), 27),
        "R_val": global_wlf[1],
        "TC(ppm)": round(res[0], 2),
        "PM(deg)": round(res[1], 2),
        "PSRR(dB)": round(res[2], 2),
        "Power(uW)": round(res[3], 2),
    }

global_wlf = [
        "3.3", "1k", "7.63",
        "2u", "2u", "5",
        "8u", "2u", "20",
        "1.2u", "2u", "3",
        "16u", "2u", "30",
        "32u", "2u", "32",
        "400n", "2u", "1",
        "4u", "2u", "10",
        "2.4u", "2u", "6",
        "8u", "2u", "20",
        "400n", "2u", "1",
        "400n", "280n", "1",
        "400n", "280n", "1",
        "8u", "2u", "20",
        "400n", "2u", "2",
]


def global_wlf_xvar_numeric() -> np.ndarray:
    """global_wlf 去掉首位 VDD 占位后的 xvar 数值向量（长度 44）。"""
    vals = [float(parse_value(v)) for v in global_wlf[1:]]
    arr = np.asarray(vals, dtype=float)
    if arr.size != TOTAL_VAR_DIM_XVAR:
        raise ValueError(f"global_wlf xvar size {arr.size} != {TOTAL_VAR_DIM_XVAR}")
    return arr

if __name__ == "__main__":
    # 15 corners：x in 0..4, y in 0..2, z 固定为 1 (27°C)
    xyz_list = [f"{x}{y}1" for x, y in itertools.product("01234", "012")]

    results = []
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = {executor.submit(run_one_xyz, xyz): xyz for xyz in xyz_list}
        for f in as_completed(futures):
            r = f.result()
            results.append(r)
            print(
                f"[{r['XYZ']}] TC={r['TC(ppm)']} PM={r['PM(deg)']} "
                f"PSRR={r['PSRR(dB)']} Power={r['Power(uW)']} uW"
            )

    df = pd.DataFrame(results)
    df.to_excel(f"bg_pvt_{datetime.now().strftime('%m%d_%H%M')}.xlsx", index=False)
