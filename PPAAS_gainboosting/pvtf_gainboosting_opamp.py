# 文件名: pvtf_gainboosting_final.py
import os
import re
import shutil
import time
import uuid
import numpy as np
import pandas as pd
import itertools
import subprocess
from datetime import datetime
from scipy.interpolate import interp1d
from concurrent.futures import ProcessPoolExecutor, as_completed
from psf_utils import PSF
from inform import Error, comment
from shlib import Run

# ==================== 1. PVT 映射表与路径配置 ====================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.2, 1: 3.3, 2: 3.4}
TEMP_MAP   = {0: -40, 1: 27}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

NETLIST_ORIG = os.path.join(BASE_DIR, "pvtf_gainboosting_opamp.scs")
PROCESS_DIR  = os.path.join(BASE_DIR, "process_dir_8.7")
ABS_MODEL    = "/home/wjfan/PDK/T65ANALOG/models/spectre/toplevel.scs"
AHDL_SIMDB_DIR = os.path.join(BASE_DIR, "Temporary_File")

RUNS_DIR = os.path.join(PROCESS_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(AHDL_SIMDB_DIR, exist_ok=True)
# 默认不保留每次仿真的 job_* 临时目录
KEEP_RAW = False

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

def _file_ready(path):
    return os.path.exists(path) and os.path.getsize(path) > 0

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
        if not _file_ready(ac_file):
            raise FileNotFoundError(f"AC file missing or empty: {ac_file}")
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
        if not _file_ready(dc_file):
            raise FileNotFoundError(f"DC file missing or empty: {dc_file}")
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
    wlf_values: 您用来优化的参数列表 (如果没有，可以传空列表)
    """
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
    
    netlist_final = os.path.join(work_dir, "input.scs")
    log_file      = os.path.join(work_dir, "spectre.out")

    # 3. 准备参数字典
    param_map = {}
    
    # [0] VDD
    if len(wlf_values) > 0:
        param_map["vdd"] = vdd_val
        
        # [1-4] Capacitors
        param_map["wc1"] = parse_value(wlf_values[1])
        param_map["lc1"] = parse_value(wlf_values[2])
        param_map["wc2"] = parse_value(wlf_values[3])
        param_map["lc2"] = parse_value(wlf_values[4])

        # Transistor Groups Mapping
        group_map = [
            (5,  8),  (8,  9),  (11, 5),  (14, 6),
            (17, 7),  (20, 14), (23, 12), (26, 11),
            (29, 2),  (32, 10), (35, 4),  (38, 13),
            (41, 1),  (44, 3)
        ]
        
        for idx_start, net_id in group_map:
            w_val = wlf_values[idx_start]
            l_val = wlf_values[idx_start+1]
            f_val = wlf_values[idx_start+2]
            
            param_map[f"w{net_id}"] = parse_value(w_val)
            param_map[f"l{net_id}"] = parse_value(l_val)
            try:
                nf_int = int(float(str(f_val)))
                param_map[f"f{net_id}"] = str(nf_int)
            except:
                param_map[f"f{net_id}"] = str(f_val)

    else:
        param_map["vdd"] = parse_value(vdd_val)
    
    # 4. 读入原始网表并修改
    try:
        with open(NETLIST_ORIG, "r") as f:
            lines = f.readlines()
            
        lines = replace_parameters_block(lines, param_map)
        
        final_lines = []
        for line in lines:
            if "toplevel.scs" in line:
                line = re.sub(r'".*toplevel\.scs"', f'"{ABS_MODEL}"', line)
                line = re.sub(r"section=[a-zA-Z0-9_]+", f"section={corner_name}", line)
            
            if "simulatorOptions" in line:
                line = re.sub(r"temp=[^ \t\n]+", f"temp={temp_val}", line)
                line = re.sub(r"tnom=[^ \t\n]+", f"tnom={temp_val}", line)
                if "ahdlsimdbdir=" not in line:
                    stripped = line.rstrip("\n")
                    if stripped.rstrip().endswith("\\"):
                        stripped = stripped.rstrip()[:-1].rstrip()
                        line = f"{stripped} ahdlsimdbdir=\"{AHDL_SIMDB_DIR}\" \\\n"
                    else:
                        line = f"{stripped} ahdlsimdbdir=\"{AHDL_SIMDB_DIR}\"\n"

            final_lines.append(line)
            
        with open(netlist_final, "w") as f:
            f.writelines(final_lines)
            
    except Exception as e:
        print(f"[Error] 网表生成失败 {xyz}: {e}")
        return [0, 0, 0, 0]

    # ===================== 核心：把所有输出扔进黑洞 / 日志 =====================
    cmd = [
        "spectre",
        "+log", log_file,
        "-format", "psfascii",
        netlist_final,
        "-raw", raw_dir,
        "-64"
    ]

    # 重定向输出，让终端彻底干净
    import subprocess
    try:
        # 关闭所有 stdout/stderr，终端完全不输出
        with open(os.devnull, 'w') as devnull:
            subprocess.run(
                cmd,
                stdout=devnull,    # 标准输出扔空
                stderr=devnull,    # 错误输出也扔空
                check=True
            )
        result = Calculate_amplifier_performance(raw_dir)
    except Exception as e:
        print(f"[早停] {xyz} 仿真失败")
        result = [0, 0, 0, 0]

    # 清理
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
    
    # 47维标准初始样本 (Finger Width, Length, NF)
    # [0] VDD, [1-4] Caps, [5-46] Transistors (14 groups * 3)
    wlf_raw = [
        # [0] VDD
        '3.3',    
        # [1-2] C_load (wc1, lc1)  Grp 15
        '40u', '100u',
        # [3-4] C_comp (wc2, lc2)  Grp 16
        '40u', '45u',
        # [5-7] Grp 1 (M62..) -> w8
        '10.15u', '2.2u', '2',    
        # [8-10] Grp 2 (M24..) -> w9
        '10.15u', '2.2u', '1',
        # [11-13] Grp 3 (M43..) -> w5
        '5u',     '2.2u', '10', 
        # [14-16] Grp 4 (M57..) -> w6
        '12.5u',  '2.2u', '4',
        # [17-19] Grp 5 (M58..) -> w7
        '7.5u',   '2.2u', '4',
        # [20-22] Grp 6 (M37..) -> w14
        '10.92u', '2.2u', '1',
        # [23-25] Grp 7 (M26..) -> w12
        '10.15u', '2.2u', '3',
        # [26-28] Grp 8 (M46..) -> w11
        '10.15u', '2.2u', '4',
        # [29-31] Grp 9 (M15..) -> w2
        '6.6u',   '2.2u', '8',
        # [32-34] Grp 10 (M19..) -> w10
        '5.1u',   '2.2u', '4',
        # [35-37] Grp 11 (M5..) -> w4
        '6.6u',   '2.2u', '4',
        # [38-40] Grp 12 (M56..) -> w13
        '30.4u',  '2.2u', '1',
        # [41-43] Grp 13 (M13..) -> w1
        '8.095u', '2.2u', '10',
        # [44-46] Grp 14 (M27..) -> w3
        '26.4u',  '2.2u', '4'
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
    
    # 固定 10 条仿真并行
    with ProcessPoolExecutor(max_workers=10) as executor:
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

    # 生成 Excel 报告
    timestamp = datetime.now().strftime('%m%d_%H%M')
    csv_filename = f"GainBoosting_PVT_{timestamp}.csv"
    
    df = pd.DataFrame(results_data)
    # 按 XYZ 排序，好看一点
    df = df.sort_values(by="XYZ")
    
    df.to_csv(csv_filename, index=False)
    
    duration = time.time() - start_time
    print(f"\n=== 全部完成，耗时 {duration:.1f} 秒 ===")
    print(f"结果已保存至: {csv_filename}")