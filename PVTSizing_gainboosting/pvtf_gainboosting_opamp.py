# 文件名: pvtf_gainboosting_final.py
import os
import re
import shutil
import subprocess
import time
import uuid
import numpy as np
import pandas as pd
import itertools
from datetime import datetime
from scipy.interpolate import interp1d
from concurrent.futures import ProcessPoolExecutor, as_completed
from psf_utils import PSF

# ==================== 1. PVT 映射表与路径配置 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.2, 1: 3.3, 2: 3.4}
TEMP_MAP   = {0: -45, 1: 27, 2: 125}

NETLIST_ORIG = os.path.join(SCRIPT_DIR, "pvtf_gainboosting_opamp.scs")
PROCESS_DIR  = os.path.join(SCRIPT_DIR, "process")
ABS_MODEL    = os.environ.get(
    "GAINBOOSTING_PDK_TOPLEVEL",
    "/home/wjtemp/T65ANALOG/models/spectre/toplevel.scs",
)

RUNS_DIR = os.path.join(PROCESS_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)
KEEP_RAW = False

# 同进程内最近一次 Spectre 启动统计（父进程经返回值汇总；勿指望跨进程全局同步）
_LAST_SPECTRE_LAUNCHES = 0
_LAST_SPECTRE_RETRIES = 0


def get_last_spectre_launch_stats():
    """返回 (launches, retries)。retries=同一 design×PVT 内额外启动次数。"""
    return int(_LAST_SPECTRE_LAUNCHES), int(_LAST_SPECTRE_RETRIES)


def _set_spectre_launch_stats(launches, retries=0):
    global _LAST_SPECTRE_LAUNCHES, _LAST_SPECTRE_RETRIES
    _LAST_SPECTRE_LAUNCHES = int(launches)
    _LAST_SPECTRE_RETRIES = int(retries)
    try:
        from simulation_tracker import record_spectre_launch_stats

        record_spectre_launch_stats(launches=launches, retries=retries)
    except Exception:
        pass

# ==================== 2. 工具函数区 ====================

def parse_value(s):
    """
    将 '70u', '1k', '1.5p' 等 Spectre 单位字符串转换为标准浮点数字符串
    例如: '70u' -> '7e-05'
    """
    s = str(s).strip().lower()
    if not s or s in ["none", "0"]:
        return "0"
    
    # 去掉引号
    s = s.strip("'\"")
    
    # 正则匹配：数字 + 单位后缀
    match = re.match(r'([+-]?\d*\.?\d+(?:e[+-]?\d+)?)([fpnumkgt]?)$', s)
    if not match:
        return s # 匹配不到就原样返回
        
    num_str, unit = match.groups()
    num = float(num_str)
    
    # 单位换算表
    multipliers = {
        'f': 1e-15, 'p': 1e-12, 'n': 1e-9, 'u': 1e-6,
        'm': 1e-3, 'k': 1e3, 'meg': 1e6, 'g': 1e9
    }
    
    val = num * multipliers.get(unit, 1.0)
    # 返回高精度字符串
    return f"{val:.15g}"

def replace_parameters_block(lines, param_map):
    """
    智能更新网表中的 parameters 定义。
    逻辑：解析原有的 parameters，用 param_map 更新它，然后重写整行。
    """
    new_lines = []
    # 转换为字符串，防止数字类型报错
    update_map = {str(k): str(v) for k, v in param_map.items()}
    
    in_params_block = False   # 标记是否处于 parameter 块中
    params_found = False      # 标记是否找到了 parameters
    
    # 暂存原参数字符串
    captured_content = []

    for line in lines:
        stripped = line.strip()
        
        # 1. 发现 parameters 开始
        if stripped.startswith("parameters"):
            in_params_block = True
            params_found = True
            # 去掉 'parameters' 关键字
            content = line.replace("parameters", "", 1).strip()
            if content: 
                captured_content.append(content)
            
            # 如果这一行就结束了（没有 \），由于是第一行，后面处理逻辑会统一处理
        
        # 2. 如果处于 parameters 块中
        if in_params_block:
            # 如果不是第一行（即 content 已经被 append 过），这行也是参数内容
            if not stripped.startswith("parameters"):
                captured_content.append(stripped)
            
            # 检查是否结束（行尾没有 \）
            if not stripped.endswith("\\"):
                # === 块结束，开始执行解析与合并 ===
                in_params_block = False
                
                # A. 拼接所有内容并清洗
                full_str = " ".join(captured_content).replace("\\", " ")
                
                # B. 解析旧参数 (简单的 k=v 解析)
                current_params = {}
                # 按空格分割，处理类似 "a=1 b=2"
                tokens = full_str.split()
                for token in tokens:
                    if "=" in token:
                        k, v = token.split("=", 1)
                        current_params[k] = v
                
                # C. 合并新参数 (update)
                current_params.update(update_map)
                
                # D. 生成新行
                new_param_str = " ".join([f"{k}={v}" for k, v in current_params.items()])
                new_lines.append(f"parameters {new_param_str}\n")
            
            # 跳过原网表的这一行（因为我们要在上面生成新的）
            continue

        # 3. 普通行直接保留
        new_lines.append(line)

    # 4. 如果整个文件都没找到 parameters，就在开头插入
    if not params_found:
        new_param_str = " ".join([f"{k}={v}" for k, v in update_map.items()])
        new_lines.insert(0, f"parameters {new_param_str}\n")
        
    return new_lines

def _make_unique_tag(xyz: str) -> str:
    """生成唯一的任务标签，防止文件冲突"""
    # 格式: xyz_pid进程号_微秒时间戳_随机码
    # 例如: 111_pid1234_170000123_a1b2c3d4
    return f"{xyz}_pid{os.getpid()}_{int(time.time()*1e6)}_{uuid.uuid4().hex[:8]}"


def _cleanup_ahdl_cache(*paths):
    """删除 Spectre 可能复用的 ahdlSimDB 缓存，避免旧编译产物干扰。"""
    for path in paths:
        if path and os.path.exists(path):
            shutil.rmtree(path, ignore_errors=True)


def _extract_last_log_lines(log_file, n=80):
    if not log_file or not os.path.exists(log_file):
        return ""
    try:
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n:])
    except OSError:
        return ""


def _ensure_spectre_include_fixup():
    """
    Cadence 自带 gcc 6.x 只找 /usr/include/sys/types.h；
    Ubuntu 20.04 头文件在 x86_64-linux-gnu 下。在项目内建兼容层，无需 sudo。
    """
    multiarch_sys = "/usr/include/x86_64-linux-gnu/sys"
    if not os.path.isdir(multiarch_sys):
        return None

    fixup_root = os.path.join(SCRIPT_DIR, ".spectre_include")
    fixup_sys = os.path.join(fixup_root, "sys")
    os.makedirs(fixup_sys, exist_ok=True)

    for name in os.listdir(multiarch_sys):
        src = os.path.join(multiarch_sys, name)
        dst = os.path.join(fixup_sys, name)
        if os.path.lexists(dst):
            continue
        try:
            os.symlink(src, dst)
        except OSError:
            if name.endswith(".h") and os.path.isfile(src):
                with open(dst, "w", encoding="utf-8") as f:
                    f.write(f'#include "{src}"\n')

    if os.path.isfile(os.path.join(fixup_sys, "types.h")):
        return fixup_root
    return None


def _prepend_include_paths(env, paths):
    for key in ("C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "CPATH"):
        existing = [p for p in env.get(key, "").split(":") if p]
        merged = []
        for path in paths:
            if path and path not in merged:
                merged.append(path)
        for path in existing:
            if path not in merged:
                merged.append(path)
        if merged:
            env[key] = ":".join(merged)


def _spectre_include_env(base_env):
    """为 Spectre AHDL 编译注入 multiarch 头文件搜索路径。"""
    env = base_env.copy()
    include_paths = []
    fixup = _ensure_spectre_include_fixup()
    if fixup:
        include_paths.append(fixup)
    multiarch = "/usr/include/x86_64-linux-gnu"
    if os.path.isfile(os.path.join(multiarch, "sys", "types.h")):
        include_paths.append(multiarch)
    _prepend_include_paths(env, include_paths)
    return env


def _find_ahdlcmi_log(work_dir):
    ahdl_root = os.path.join(work_dir, "input.ahdlSimDB")
    if not os.path.isdir(ahdl_root):
        return None
    for root, _, files in os.walk(ahdl_root):
        if "ahdlcmi.out" in files:
            return os.path.join(root, "ahdlcmi.out")
    return None


def run_spectre_command(cmd, log_file, cwd=None):
    """在独立工作目录内启动 Spectre，避免多进程共享 input.ahdlSimDB。"""
    env = _spectre_include_env(os.environ)
    os.makedirs(cwd or ".", exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as log:
        process = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            shell=False,
            env=env,
            cwd=cwd,
        )
        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"Spectre exited with code {process.returncode}")

# ==================== 3. 核心性能提取函数 ====================

def Calculate_amplifier_performance(raw_dir):
    """
    从 Spectre 结果文件夹 (raw_dir) 中读取 .ac 和 .dc 文件
    提取: 增益(Gain), 带宽(GBW), 相位裕度(PM), 功耗(Power)
    """
    ac_file = os.path.join(raw_dir, "ac.ac")
    dc_file = os.path.join(raw_dir, "dcOp.dc") # 注意这里是 dcOp.dc 因为您网表写的是 dcOp

    # 默认返回值 (提取失败时返回)
    gain_db, gbw_mhz, pm_deg, power_uw = 0.0, 0.0, 0.0, 0.0

    # ------ 1. AC 分析 (Gain, GBW, PM) ------
    try:
        # 读取 AC 数据
        ac_data = PSF(ac_file)
        freq = ac_data.get_sweep().abscissa # 频率轴
        
        # 关键点：读取全差分输出 VOUT+ 和 VOUT-
        # Spectre输出名字里可能有转义符，比如 "VOUT\+"
        # 我们可以尝试两种名字，防止报错
        try:
            vp = ac_data.get_signal("VOUT+").ordinate
        except:
            vp = ac_data.get_signal("VOUT\\+").ordinate
            
        try:
            vn = ac_data.get_signal("VOUT-").ordinate
        except:
            vn = ac_data.get_signal("VOUT\\-").ordinate

        # 计算差分电压: Vdiff = Vp - Vn
        v_diff = vp - vn
        v_abs = np.abs(v_diff)
        v_db  = 20 * np.log10(v_abs + 1e-20) # 加个极小值防log(0)

        # A. 计算低频增益 (取 1kHz 处的值)
        idx_1hz = np.argmin(np.abs(freq - 1.0))
        gain_db = v_db[idx_1hz]

        # 准备插值用的已排序数组
        sorted_indices = np.argsort(freq)
        freq_sorted    = freq[sorted_indices]
        v_db_sorted    = v_db[sorted_indices]

        # B. 计算 GBW (单位增益带宽, 0dB 频率)
        # 只有当增益穿过 0dB 时才能计算
        if v_db.max() > 0 and v_db.min() < 0:
            # 用插值函数找 v_db = 0 对应的频率
            f_interp = interp1d(v_db_sorted, freq_sorted, kind='linear', fill_value="extrapolate")
            gbw_hz = f_interp(0)
            gbw_mhz = gbw_hz / 1e6
        else:
            gbw_hz = 0
            gbw_mhz = 0.0

        # C. 计算相位裕度 (PM)
        # 计算相位角度 (deg)
        phase = np.angle(v_diff, deg=True)
        phase_sorted = phase[sorted_indices]

        if gbw_hz > 0:
            # 找到 GBW 处的相位
            f_phase_interp = interp1d(freq_sorted, phase_sorted, kind='linear', fill_value="extrapolate")
            phase_at_gbw = f_phase_interp(gbw_hz)
            
            # PM = 180 + Phase(GBW)
            # 还要处理相位卷绕问题 (如果相位是 -150，PM=30；如果相位是 30，可能需要减360等，通常是加180)
            # 假设 Spectre 输出在 (-180, 180] 区间
            pm_deg = 180 + phase_at_gbw
            
            # 简单的归一化到 0~180 (可选)
            while pm_deg < 0: pm_deg += 360
            while pm_deg > 360: pm_deg -= 360
            
    except Exception as e:
        print(f"  [Error] AC 提取失败: {e}")

    # ------ 2. DC 分析 (Power) ------
    try:
        dc_data = PSF(dc_file)
        
        # 关键点：读取 V8 支路的电流 (您网表中电源名为 V8)
        # 通常电流名为 "V8:p" (port current)
        i_source = dc_data.get_signal("V8:p").ordinate
        # 如果是 list 取第一个值
        if hasattr(i_source, '__len__'): i_source = i_source[0]
        
        # 获取电压值 (从 V8 的电压或者直接用 parameters)
        # 这里尝试直接读取网表 parameter 中的 vdd 设定更简单，或者读 AVDD 节点电压
        try:
            v_supply = dc_data.get_signal("AVDD").ordinate
            if hasattr(v_supply, '__len__'): v_supply = v_supply[0]
        except:
            v_supply = 3.3 # 默认值作为备用

        # 功耗 = 电压 * 电流 (绝对值)
        power_uw = abs(i_source) * abs(v_supply) * 1e6

    except Exception as e:
        print(f"  [Error] Power 提取失败: {e}")

    return [gain_db, gbw_mhz, pm_deg, power_uw]

# ==================== 4. 主仿真流程函数 ====================

def pvtf_gainboosting_circuit(xyz, wlf_values):
    """
    运行单次仿真。
    xyz: 字符串, 如 "111" 代表 Process角=1, VDD=1, Temp=1
    wlf_values: 88 维参数列表 [VDD, 6 caps, 27×(W,L,NF)]；传 [] 则仅用 corner 的 VDD
    """
    if isinstance(wlf_values, str):
        raise TypeError(
            "wlf_values 应为参数列表，不是文件名字符串。"
            "示例: pvtf_gainboosting_circuit('111', wlf_raw) 或传 [] 使用网表默认参数。"
        )
    # 用 len 判断，避免 numpy 数组触发 "truth value is ambiguous"
    if len(wlf_values) not in (0, 88):
        raise ValueError(
            f"wlf_values 需要恰好 88 个元素 [VDD + 6 caps + 27*(W,L,NF)]，当前有 {len(wlf_values)} 个"
        )

    # 1. 解析 XYZ
    x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])
    
    corner_name = CORNER_MAP.get(x, "tt_lib")
    vdd_val     = VDD_MAP.get(y, 3.3)
    temp_val    = TEMP_MAP.get(z, 27)

    # 2. 准备运行目录
    tag = _make_unique_tag(xyz)
    work_dir = os.path.join(RUNS_DIR, f"job_{tag}")
    raw_dir  = os.path.join(work_dir, "raw")
    
    os.makedirs(raw_dir, exist_ok=True)

    # 清理可能复用的 AHDL 缓存，避免 bsource_* 编译产物和当前网表不一致。
    _cleanup_ahdl_cache(
        os.path.join(work_dir, "input.ahdlSimDB"),
        os.path.join(SCRIPT_DIR, "input.ahdlSimDB"),
        os.path.join(os.getcwd(), "input.ahdlSimDB"),
    )
    
    netlist_final = os.path.join(work_dir, "input.scs")
    log_file      = os.path.join(work_dir, "spectre.out")

    # 3. 准备参数字典
    param_map = {}
    
    # [0] VDD
    if len(wlf_values) > 0:
        # FIXED: Use the VDD from the XYZ corner map, NOT the agent's parameter
        # param_map["vdd"] = parse_value(wlf_values[0]) 
        param_map["vdd"] = vdd_val
        
        # [1-6] Capacitors (与 generate_gainboosting.py / 最新网表一致)
        # C_load (C1,C2): [1]W,[2]L -> wc1, lc1
        param_map["wc1"] = parse_value(wlf_values[1])
        param_map["lc1"] = parse_value(wlf_values[2])
        # C_comp_OP2 (C3,C4): [3]W,[4]L -> wc2, lc2
        param_map["wc2"] = parse_value(wlf_values[3])
        param_map["lc2"] = parse_value(wlf_values[4])
        # C_comp_OP1 (C5,C6): [5]W,[6]L -> wc3, lc3
        param_map["wc3"] = parse_value(wlf_values[5])
        param_map["lc3"] = parse_value(wlf_values[6])

        # Transistor Groups: wlf index start -> netlist id (w1..w27 顺序)
        # start_idx = 7 + 3*(net_id-1)
        group_map = [(7 + 3 * (net_id - 1), net_id) for net_id in range(1, 28)]
        
        for idx_start, net_id in group_map:
            # wlf_values layout: [W, L, NF]
            w_val = wlf_values[idx_start]
            l_val = wlf_values[idx_start+1]
            f_val = wlf_values[idx_start+2]
            
            param_map[f"w{net_id}"] = parse_value(w_val)
            param_map[f"l{net_id}"] = parse_value(l_val)
            # NF 必须是整数
            try:
                # 兼容字符串 '10' 或 float 10.0
                nf_int = int(float(str(f_val)))
                param_map[f"f{net_id}"] = str(nf_int)
            except:
                param_map[f"f{net_id}"] = str(f_val)

    else:
        # Fallback if wlf_values empty
        param_map["vdd"] = parse_value(vdd_val)
    
    # 如果 wlf_values 里有参数，可以在这里映射，例如:
    # param_map["w1"] = parse_value(wlf_values[0])
    
    # 4. 读入原始网表并修改
    try:
        with open(NETLIST_ORIG, "r") as f:
            lines = f.readlines()
            
        # 步骤 4.1: 替换 parameters
        lines = replace_parameters_block(lines, param_map)
        
        final_lines = []
        for line in lines:
            # 步骤 4.2: 修改工艺库路径
            if "toplevel.scs" in line:
                # 替换路径
                line = re.sub(r'".*toplevel\.scs"', f'"{ABS_MODEL}"', line)
                # 替换 section (工艺角)
                line = re.sub(r"section=[a-zA-Z0-9_]+", f"section={corner_name}", line)
            
            # 步骤 4.3: 修改 Temp 和 TNOM
            if "simulatorOptions" in line:
                # 替换 temp=27 为 temp=实际值
                line = re.sub(r"temp=[^ \t\n]+", f"temp={temp_val}", line)
                line = re.sub(r"tnom=[^ \t\n]+", f"tnom={temp_val}", line)
                
            final_lines.append(line)
            
        # 写入新网表
        with open(netlist_final, "w") as f:
            f.writelines(final_lines)
            
    except Exception as e:
        print(f"[Error] 网表处理错误: {e}")
        return [0, 0, 0, 0]

    # 5. 调用 Spectre（必须在 work_dir 内启动，且强制重编译 Verilog-A）
    cmd = [
        "spectre",
        "-64",
        "-va,forcecompile",
        "+log", log_file,
        "-format", "psfascii",
        "input.scs",
        "-raw", "raw",
    ]

    spectre_launches = 0
    spectre_retries = 0
    _set_spectre_launch_stats(0, 0)

    try:
        run_spectre_command(cmd, log_file, cwd=work_dir)
        spectre_launches = 1
        _set_spectre_launch_stats(spectre_launches, spectre_retries)
        result = Calculate_amplifier_performance(raw_dir)

    except Exception as e:
        spectre_launches = 1
        _set_spectre_launch_stats(spectre_launches, spectre_retries)
        print(f"[Spectre Error] ({xyz}): {e} | log={log_file}")
        tail = _extract_last_log_lines(log_file)
        if tail:
            print(f"----- spectre.out 末尾 -----\n{tail}\n----- end -----")
        ahdl_log = _find_ahdlcmi_log(work_dir)
        if ahdl_log:
            ahdl_tail = _extract_last_log_lines(ahdl_log, n=40)
            if ahdl_tail:
                print(f"----- ahdlcmi.out ({ahdl_log}) -----\n{ahdl_tail}\n----- end -----")
        # 当前路径无 AHDL 自动重试；若日后增加重试，须把额外启动记入 spectre_retries，
        # 且不得并入 Simulation_Count（评估尝试仍只计 1）。
        result = [0, 0, 0, 0]

    # 6. 清理临时文件
    if not KEEP_RAW:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except:
            pass

    return result

# ==================== 5. 并行测试入口 ====================

# 包装函数，用于 ProcessPoolExecutor 调用 (必须是顶层函数)
def run_one_xyz_task(xyz_str):
    # 使用如果不传参，默认使用全局定义的 wlf_raw
    # 注意: 多进程中全局变量 wlf_raw 是可以访问的 (Copy-on-Write)
    # 但为了保险，也可以在此处重新定义或传参
    
    current_wlf = wlf_raw 
    
    res = pvtf_gainboosting_circuit(xyz_str, current_wlf)
    
    # 返回字典格式，方便转 DataFrame
    return {
        "XYZ": xyz_str,
        "Corner": CORNER_MAP.get(int(xyz_str[0])),
        "VDD(V)": VDD_MAP.get(int(xyz_str[1])),
        "Temp(C)": TEMP_MAP.get(int(xyz_str[2])),
        "Gain(dB)": round(res[0], 2),
        "GBW(MHz)": round(res[1], 2),
        "PM(deg)":  round(res[2], 2),
        "Power(uW)": round(res[3], 2)
    }

if __name__ == "__main__":
    
    # 88维标准初始样本 (与 generate_gainboosting.py / 最新网表默认值一致)
    # [0] VDD, [1-6] Caps, [7-87] Transistors (27 groups * 3)
    wlf_raw = [
        # [0] VDD
        '3.3',
        # [1-2] C_load (wc1, lc1)
        '40u', '100u',
        # [3-4] C_comp_OP2 (wc2, lc2)
        '40u', '45u',
        # [5-6] C_comp_OP1 (wc3, lc3)
        '40u', '45u',
        # [7-9]   w1  (M13,M14,M17,M18)
        '8.095u', '2.2u', '10',
        # [10-12] w2  (M12,M16)
        '6.6u', '2.2u', '8',
        # [13-15] w3  (M27,M28)
        '26.4u', '2.2u', '4',
        # [16-18] w4  (M5,M6)
        '6.6u', '2.2u', '4',
        # [19-21] w5  (M41-M44)
        '5u', '2.2u', '10',
        # [22-24] w6  (M57,M60)
        '12.5u', '2.2u', '4',
        # [25-27] w7  (M58,M59)
        '7.5u', '2.2u', '4',
        # [28-30] w8  (M61-M64)
        '10.15u', '2.2u', '2',
        # [31-33] w9  (M1,M2,M9)
        '10.15u', '2.2u', '1',
        # [34-36] w10 (M19,M20)
        '5.1u', '2.2u', '4',
        # [37-39] w11 (M45,M46)
        '10.15u', '2.2u', '4',
        # [40-42] w12 (M25,M26)
        '10.15u', '2.2u', '3',
        # [43-45] w13 (M55,M56)
        '30.4u', '2.2u', '1',
        # [46-48] w14 (M37,M38)
        '10.92u', '2.2u', '1',
        # [49-51] w15 (M11,M15)
        '6.6u', '2.2u', '8',
        # [52-54] w16 (M21,M22)
        '5.1u', '2.2u', '4',
        # [55-57] w17 (M3,M4,M10)
        '10.15u', '2.2u', '1',
        # [58-60] w18 (M7,M8)
        '6.6u', '2.2u', '4',
        # [61-63] w19 (M35,M36)
        '6.6u', '2.2u', '4',
        # [64-66] w20 (M49,M50)
        '6.6u', '2.2u', '4',
        # [67-69] w21 (M53,M54)
        '10.15u', '2.2u', '1',
        # [70-72] w22 (M23,M24)
        '10.15u', '2.2u', '1',
        # [73-75] w23 (M29-M32)
        '8.095u', '2.2u', '10',
        # [76-78] w24 (M47,M48)
        '6.6u', '2.2u', '8',
        # [79-81] w25 (M33,M34)
        '6.6u', '2.2u', '4',
        # [82-84] w26 (M39,M40)
        '10.15u', '2.2u', '2',
        # [85-87] w27 (M51,M52)
        '10.15u', '2.2u', '1',
    ]
    
    # 配置要跑的 XYZ 组合
    # 例如: 5个工艺角 * 3个电压 * 3个温度 = 45 个 Case
    # itertools.product 生成笛卡尔积
    xyz_list = [f"{x}{y}{z}" for x, y, z in itertools.product("01234", "012", "012")]
    
    # 也可以只跑几个测试
    # xyz_list = ["111", "000", "222"] 

    print(f"=== 开始并行仿真 {len(xyz_list)} 个 Corner ===")
    start_time = time.time()
    
    results_data = []
    
    # 使用所有 CPU 核进行并行仿真
    # max_workers=os.cpu_count() 会自动检测您的 CPU 核数 (如 16 核)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        # 提交所有任务
        future_dict = {executor.submit(run_one_xyz_task, xyz): xyz for xyz in xyz_list}
        
        # 获取结果 (即时获取完成的任务)
        for future in as_completed(future_dict):
            xyz = future_dict[future]
            try:
                r = future.result()
                results_data.append(r)
                # 打印进度
                print(f"[{xyz}] Gain={r['Gain(dB)']}dB, GBW={r['GBW(MHz)']}MHz, PM={r['PM(deg)']}°, P={r['Power(uW)']}uW")
            except Exception as e:
                print(f"[{xyz}] 任务异常: {e}")

    timestamp = datetime.now().strftime('%m%d_%H%M')
    csv_filename = os.path.join(PROCESS_DIR, f"GainBoosting_PVT_{timestamp}.csv")
    os.makedirs(PROCESS_DIR, exist_ok=True)

    df = pd.DataFrame(results_data)
    if df.empty:
        print("警告：没有任何仿真结果，跳过 CSV 保存。")
    else:
        df = df.sort_values(by="XYZ")
        df.to_csv(csv_filename, index=False)
    
    duration = time.time() - start_time
    print(f"\n=== 全部完成，耗时 {duration:.1f} 秒 ===")
    print(f"结果已保存至: {csv_filename}")