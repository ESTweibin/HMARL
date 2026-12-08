# 文件名: pvtf_comparator.py
import os
import re
import sys
import shutil
import time
import uuid
import numpy as np
import pandas as pd
import itertools
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from psf_utils import PSF
import subprocess

# ==================== 1. PVT 映射表与路径配置 ====================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP   = {0: -40,  1:  27, 2: 125}

# 自动获取脚本所在目录，确保在服务器上能正确找到相对路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 原始网表绝对路径 (请确保这两个文件在脚本同目录下)
NETLIST_TRAN = os.path.join(BASE_DIR, "comptran.scs")
NETLIST_PSS  = os.path.join(BASE_DIR, "comppss.scs")

# 结果生成目录
PROCESS_DIR  = os.path.join(BASE_DIR, "process_comparator_9.12")
RUNS_DIR     = os.path.join(PROCESS_DIR, "runs")
ABS_MODEL    = "/home/wjtemp/Yingbang_test1/Yingbang_test/mymodel/foldedcascode/T65ANALOG/models/spectre/toplevel.scs"

os.makedirs(RUNS_DIR, exist_ok=True)
KEEP_RAW = False  # 设置为 True 以保留 raw 数据用于调试

# 指标统一单位：u(1e-6)，使用浮点数。
UNIT_SCALE = 1e6

# 失败仿真回退值（u单位浮点）：设为极大，确保不会被误判为高质量样本。
FAIL_RESULT = [1e9, 1e9, 1e9]


def _log_sim_fail(xyz, stage, err=None, log_file=None):
    msg = f"仿真失败 | PVT={xyz} | 阶段={stage}"
    if err is not None:
        msg += f" | 错误={err}"
    if log_file:
        msg += f" | 日志路径：{log_file}"  # 🔥 这里强制输出日志路径
    print(msg)
    return msg  # 避免少返回值

# ==================== 2. 工具函数区 (完全复用 gainboosting 风格) ====================

def parse_value(s):
    """spectre 单位转换"""
    s = str(s).strip().lower()
    if not s or s in ["none", "0"]:
        return "0"
    
    s = s.strip("'\"")
    match = re.match(r'([+-]?\d*\.?\d+(?:e[+-]?\d+)?)([fpnumkgt]?)$', s)
    if not match:
        return s 
        
    num_str, unit = match.groups()
    num = float(num_str)
    multipliers = {
        'f': 1e-15, 'p': 1e-12, 'n': 1e-9, 'u': 1e-6,
        'm': 1e-3, 'k': 1e3, 'meg': 1e6, 'g': 1e9
    }
    val = num * multipliers.get(unit, 1.0)
    return f"{val:.15g}"

def replace_parameters_block(lines, param_map):
    """
    智能更新网表中的 parameters 定义。
    """
    new_lines = []
    # 强制所有值转 string
    update_map = {str(k): str(v) for k, v in param_map.items()}
    
    in_params_block = False
    params_found = False
    captured_content = []

    for line in lines:
        stripped = line.strip()
        
        if stripped.startswith("parameters"):
            in_params_block = True
            params_found = True
            content = line.replace("parameters", "", 1).strip()
            if content: 
                captured_content.append(content)
        
        if in_params_block:
            if not stripped.startswith("parameters"):
                captured_content.append(stripped)
            
            if not stripped.endswith("\\"):
                in_params_block = False
                full_str = " ".join(captured_content).replace("\\", " ")
                current_params = {}
                tokens = full_str.split()
                for token in tokens:
                    if "=" in token:
                        k, v = token.split("=", 1)
                        current_params[k] = v
                
                # 更新值
                current_params.update(update_map)
                new_param_str = " ".join([f"{k}={v}" for k, v in current_params.items()])
                
                # 每5个参数换一行
                param_items = new_param_str.split(" ")
                formatted_lines = []
                for i in range(0, len(param_items), 5):
                    chunk = " ".join(param_items[i:i+5])
                    if i + 5 < len(param_items):
                        formatted_lines.append(f"    {chunk} \\")
                    else:
                        formatted_lines.append(f"    {chunk}")
                
                new_lines.append(f"parameters \\\n" + "\n".join(formatted_lines) + "\n")
            continue

        new_lines.append(line)

    if not params_found:
        new_param_str = " ".join([f"{k}={v}" for k, v in update_map.items()])
        new_lines.insert(0, f"parameters {new_param_str}\n")
        
    return new_lines

def _make_unique_tag(xyz: str) -> str:
    """生成唯一的任务标签"""
    short_hash = uuid.uuid4().hex[:4]
    return f"{xyz}_{short_hash}"

def run_spectre_command(cmd, log_file):
    """运行 Spectre 命令 (模拟 shlib.Run)"""
    env = os.environ.copy()
    env["CDS_AHDLCMI_ENABLE"] = "NO"
    
    with open(log_file, "w") as log:
        process = subprocess.Popen(
            cmd, 
            stdout=log, 
            stderr=subprocess.STDOUT, 
            shell=False,
            env=env
        )
        process.wait()
        if process.returncode != 0:
            raise RuntimeError(f"Spectre exited with code {process.returncode}")


def _sanitize_result(result):
    vals = np.array(result, dtype=float).flatten()
    if vals.shape[0] < 3:
        return FAIL_RESULT.copy(), "sanitize:shape"
    if not np.all(np.isfinite(vals[:3])):
        return FAIL_RESULT.copy(), "sanitize:nonfinite"
    if np.any(vals[:3] < 0):
        return FAIL_RESULT.copy(), "sanitize:negative"

    # 结果上限保护：防止异常但有限值污染训练
    noise_u, offset_u, power_u = float(vals[0]), float(vals[1]), float(vals[2])
    if noise_u > 1e6 or offset_u > 1e7 or power_u > 1e6:
        return FAIL_RESULT.copy(), "sanitize:out_of_range"

    return [noise_u, offset_u, power_u], None

# ==================== 3. 核心性能提取函数 ====================

def Calculate_comparator_performance(raw_dir_tran, raw_dir_pss, vdd_val):
    """提取: Offset, Power, Input Noise"""
    tran_file = os.path.join(raw_dir_tran, "tran.tran.tran")
    pss_candidates = [
        os.path.join(raw_dir_pss, "pnoise.0.pmjitter.pnoise"),
        os.path.join(raw_dir_pss, "pnoise.pnoise"),
    ]
    pss_file = next((p for p in pss_candidates if os.path.exists(p)), pss_candidates[0])

    offset_v = np.nan
    power_w  = np.nan
    input_noise_v = np.nan
    extract_diag = []

    # ------ 1. Tran 分析 (Offset, Power) ------
    if os.path.exists(tran_file):
        try:
            tran_data = PSF(tran_file)

            def _get_signal_ordinate(psf_obj, names):
                for name in names:
                    try:
                        return psf_obj.get_signal(name).ordinate
                    except Exception:
                        continue
                try:
                    for name in getattr(psf_obj, "all_signal_names", []):
                        try:
                            return psf_obj.get_signal(name).ordinate
                        except Exception:
                            continue
                except Exception:
                    pass
                return None
            
            # (A) Offset: VOP 穿过 1.65V 时, VIP - VIN
            try:
                time_axis = tran_data.get_sweep().abscissa
                try: vop = tran_data.get_signal("VOP").ordinate
                except: vop = tran_data.get_signal("/VOP").ordinate
                
                try: vip = tran_data.get_signal("VIP").ordinate
                except: vip = tran_data.get_signal("/VIP").ordinate
                
                try: vin = tran_data.get_signal("VIN").ordinate
                except: vin = tran_data.get_signal("/VIN").ordinate

                threshold = 1.65
                cross_indices = np.where(np.diff(np.sign(vop - threshold)) > 0)[0]
                
                if len(cross_indices) > 0:
                    idx = cross_indices[0]
                    # 线性插值，精确计算穿过阈值的时刻的VIP和VIN
                    t_cross = time_axis[idx] + (threshold - vop[idx]) / (vop[idx+1] - vop[idx]) * (time_axis[idx+1] - time_axis[idx])
                    vip_cross = vip[idx] + (t_cross - time_axis[idx]) / (time_axis[idx+1] - time_axis[idx]) * (vip[idx+1] - vip[idx])
                    vin_cross = vin[idx] + (t_cross - time_axis[idx]) / (time_axis[idx+1] - time_axis[idx]) * (vin[idx+1] - vin[idx])
                    
                    offset_v = np.abs(vip_cross - vin_cross)
            except:
                pass

            # (B) Power: abs(avg(i(V0:p))) * VDD -> Use Integration for accuracy
            try:
                try: i_v0 = tran_data.get_signal("V0:p").ordinate
                except: i_v0 = tran_data.get_signal("/V0/PLUS").ordinate

                # Use trapz integration to handle variable time steps correctly
                if "time_axis" not in locals():
                    time_axis = tran_data.get_sweep().abscissa
                total_charge = np.trapz(np.abs(i_v0), time_axis)
                total_time = time_axis[-1] - time_axis[0]

                avg_current = total_charge / total_time
                power_w = avg_current * vdd_val
            except:
                pass
                
        except:
            pass

    # ------ 2. PSS/Pnoise 分析 (Noise) ------
    if os.path.exists(pss_file):
        extract_diag.append(f"postproc:pnoise_file={os.path.basename(pss_file)}")
        try:
            pnoise_data = PSF(pss_file)
            freq = pnoise_data.get_sweep().abscissa
            
            try:
                candidate_names = [
                    "out",
                    "/out",
                    "onoise",
                    "/onoise",
                    "inoise",
                    "/inoise",
                    "VOP",
                    "/VOP",
                    "VON",
                    "/VON",
                    "VOP,VON",
                    "/VOP,/VON",
                    "v(VOP,VON)",
                    "VOP VON",
                    "VOP:VON",
                    "vop,von",
                    "v(vop,von)",
                ]
                out_noise = _get_signal_ordinate(pnoise_data, candidate_names)
                selected_key = None
                for _k in candidate_names:
                    try:
                        _ = pnoise_data.get_signal(_k).ordinate
                        selected_key = _k
                        break
                    except Exception:
                        continue

                if out_noise is None:
                    try:
                        names = list(getattr(pnoise_data, "all_signal_names", []))
                    except Exception:
                        names = []

                    lower_names = [n.lower() for n in names]
                    prefer_idx = None
                    for i, lname in enumerate(lower_names):
                        if "vop" in lname and "von" in lname:
                            prefer_idx = i
                            break
                    if prefer_idx is not None:
                        try:
                            selected_key = names[prefer_idx]
                            out_noise = pnoise_data.get_signal(names[prefer_idx]).ordinate
                        except Exception:
                            out_noise = None
                    elif names:
                        try:
                            selected_key = names[0]
                            out_noise = pnoise_data.get_signal(names[0]).ordinate
                        except Exception:
                            out_noise = None

                    if out_noise is None:
                        print(f"pnoise signal not found; available (first 8): {names[:8]}")
                        extract_diag.append("postproc:pnoise_signal_not_found")
                        raise ValueError("pnoise output signal not found")

                if freq is None or len(freq) == 0:
                    extract_diag.append("postproc:pnoise_freq_empty")
                    raise ValueError("pnoise freq empty")
                if out_noise is None or len(out_noise) == 0:
                    extract_diag.append("postproc:pnoise_out_empty")
                    raise ValueError("pnoise out empty")

                sort_idx = np.argsort(freq)
                freq = np.asarray(freq)[sort_idx]
                out_noise = np.asarray(out_noise)[sort_idx]

                if len(freq) != len(out_noise):
                    extract_diag.append(f"postproc:pnoise_len_mismatch:{len(freq)}!={len(out_noise)}")
                    raise ValueError("pnoise length mismatch")

                f_lo = max(1.0, float(np.min(freq)))
                f_hi = min(500e6, float(np.max(freq)))
                if f_hi <= f_lo:
                    extract_diag.append(f"postproc:pnoise_band_invalid:{f_lo}~{f_hi}")
                    raise ValueError("pnoise band invalid")

                mask = (freq >= f_lo) & (freq <= f_hi)
                f_valid = freq[mask]
                out_valid = np.abs(out_noise[mask])

                if len(f_valid) < 2:
                    extract_diag.append(f"postproc:pnoise_points_too_few:{len(f_valid)}")
                    raise ValueError("pnoise valid points too few")

                if np.any(~np.isfinite(out_valid)):
                    n_nf = int(np.sum(~np.isfinite(out_valid)))
                    extract_diag.append(f"postproc:pnoise_nonfinite:{n_nf}")
                    out_valid = np.nan_to_num(out_valid, nan=0.0, posinf=0.0, neginf=0.0)

                integ_sq = np.trapz(out_valid**2, f_valid)
                if (not np.isfinite(integ_sq)) or (integ_sq < 0):
                    extract_diag.append(f"postproc:pnoise_integ_invalid:{integ_sq}")
                    raise ValueError("pnoise integral invalid")

                output_noise_rms = np.sqrt(integ_sq)
                input_noise_v = output_noise_rms / 240.0

                # noise extraction debug log disabled

            except Exception as e:
                extract_diag.append(f"postproc:pnoise_exception:{e}")
        except:
            pass

    # 统一转换为微单位（u = 1e-6）：
    # offset: V -> uV, power: W -> uW, noise: V -> uV
    offset_u = np.nan if not np.isfinite(offset_v) else (offset_v * 1e6)
    power_u = np.nan if not np.isfinite(power_w) else (power_w * 1e6)
    input_noise_u = np.nan if not np.isfinite(input_noise_v) else (input_noise_v * 1e6)

    return [input_noise_u, offset_u, power_u], extract_diag

# ==================== 4. 主仿真流程函数 ====================

def pvtf_comparator_circuit(xyz, wlf_values, return_log_path=False):
    """运行单次仿真 (Tran + PSS)"""
    # ========== 修复 1：兼容 PPAAS 传入的 list xyz ==========
    if isinstance(xyz, (list, tuple)):
        x, y, z = map(int, xyz)
    else:
        x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])

    corner_name = CORNER_MAP.get(x, "tt_lib")
    vdd_val     = VDD_MAP.get(y, 3.3)
    temp_val    = TEMP_MAP.get(z, 27)

    tag = _make_unique_tag(f"{x}{y}{z}")
    work_dir = os.path.join(RUNS_DIR, f"job_{tag}")
    raw_dir_tran = os.path.join(work_dir, "raw_tran")
    raw_dir_pss  = os.path.join(work_dir, "raw_pss")
    
    os.makedirs(raw_dir_tran, exist_ok=True)
    os.makedirs(raw_dir_pss, exist_ok=True)
    
    scs_tran_final = os.path.join(work_dir, "input_tran.scs")
    scs_pss_final  = os.path.join(work_dir, "input_pss.scs")
    log_tran       = os.path.join(work_dir, "spectre_tran.out")
    log_pss        = os.path.join(work_dir, "spectre_pss.out")

    param_map = {}
    param_map["VDD"] = parse_value(vdd_val)
    
    if len(wlf_values) >= 24:
        def _safe_nf(v):
            return str(int(np.clip(int(round(v)), 1, 20)))
        param_map["w1"] = parse_value(wlf_values[0])
        param_map["l1"] = parse_value(wlf_values[1])
        param_map["f1"] = _safe_nf(wlf_values[2])
        param_map["w2"] = parse_value(wlf_values[3])
        param_map["l2"] = parse_value(wlf_values[4])
        param_map["f2"] = _safe_nf(wlf_values[5])
        param_map["w3"] = parse_value(wlf_values[6])
        param_map["l3"] = parse_value(wlf_values[7])
        param_map["f3"] = _safe_nf(wlf_values[8])
        param_map["w4"] = parse_value(wlf_values[9])
        param_map["l4"] = parse_value(wlf_values[10])
        param_map["f4"] = _safe_nf(wlf_values[11])
        param_map["w5"] = parse_value(wlf_values[12])
        param_map["l5"] = parse_value(wlf_values[13])
        param_map["f5"] = _safe_nf(wlf_values[14])
        param_map["w6"] = parse_value(wlf_values[15])
        param_map["l6"] = parse_value(wlf_values[16])
        param_map["f6"] = _safe_nf(wlf_values[17])
        param_map["w7"] = parse_value(wlf_values[18])
        param_map["l7"] = parse_value(wlf_values[19])
        param_map["f7"] = _safe_nf(wlf_values[20])
        param_map["w8"] = parse_value(wlf_values[21])
        param_map["l8"] = parse_value(wlf_values[22])
        param_map["f8"] = _safe_nf(wlf_values[23])
        if len(wlf_values) >= 25:
            param_map["c0"] = parse_value(wlf_values[24])

    for (orig_file, final_file) in [(NETLIST_TRAN, scs_tran_final), (NETLIST_PSS, scs_pss_final)]:
        try:
            if not os.path.exists(orig_file):
                _log_sim_fail(f"{x}{y}{z}", "netlist-missing", f"missing: {orig_file}")
                if return_log_path:
                    return FAIL_RESULT.copy(), log_pss, work_dir
                return FAIL_RESULT.copy()
            with open(orig_file, "r") as f:
                lines = f.readlines()
            lines = replace_parameters_block(lines, param_map)
            final_lines = []
            for line in lines:
                if "toplevel.scs" in line:
                    line = re.sub(r'include\s+".*toplevel\.scs"', f'include "{ABS_MODEL}"', line)
                    line = re.sub(r"section=[a-zA-Z0-9_]+", f"section={corner_name}", line)
                if "simulatorOptions" in line:
                    line = re.sub(r"temp=[^ \t\n]+", f"temp={temp_val}", line)
                    line = re.sub(r"tnom=[^ \t\n]+", f"tnom={temp_val}", line)
                final_lines.append(line)
            with open(final_file, "w") as f:
                f.writelines(final_lines)
        except Exception as e:
            _log_sim_fail(f"{x}{y}{z}", "netlist-processing", e)
            if return_log_path:
                return FAIL_RESULT.copy(), log_pss, work_dir
            return FAIL_RESULT.copy()

    cmd_tran = ["spectre", "+aps", "+log", log_tran, "-format", "psfascii", scs_tran_final, "-raw", raw_dir_tran, "-64"]
    try:
        run_spectre_command(cmd_tran, log_tran)
    except Exception as e:
        _log_sim_fail(f"{x}{y}{z}", "spectre-tran", e, log_tran)
        if return_log_path:
            return FAIL_RESULT.copy(), log_tran, work_dir
        return FAIL_RESULT.copy()

    cmd_pss = ["spectre", "+aps", "+log", log_pss, "-format", "psfascii", scs_pss_final, "-raw", raw_dir_pss, "-64"]
    try:
        run_spectre_command(cmd_pss, log_pss)
    except Exception as e:
        _log_sim_fail(f"{x}{y}{z}", "spectre-pss", e, log_pss)
        if return_log_path:
            return FAIL_RESULT.copy(), log_pss, work_dir
        return FAIL_RESULT.copy()

    result, extract_diag = Calculate_comparator_performance(raw_dir_tran, raw_dir_pss, vdd_val)
    sanitized, sanitize_reason = _sanitize_result(result)

    if sanitized == FAIL_RESULT:
        reason = sanitize_reason or "sanitize:unknown"
        diag = ";".join(extract_diag) if extract_diag else "none"
        stage = "postproc-failed" if any(d.startswith("postproc:") for d in extract_diag) else "result-sanitize"
        _log_sim_fail(f"{x}{y}{z}", stage, f"reason={reason} | raw={result} | diag={diag}", log_pss)

    if not KEEP_RAW and sanitized != FAIL_RESULT:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

    if return_log_path:
        return sanitized.copy(), log_pss, work_dir
    else:
        return sanitized.copy()


def pvtf_comparator_circuit_compat(xyz, params):
    """
    兼容两种参数格式:
    - 25维: 直接为 comparator 参数 [W, L, NF]*8 + [c0]
    - 26维: gainboosting 风格 [VDD] + 25维参数
    """
    if len(params) == 26:
        return pvtf_comparator_circuit(xyz, params[1:])
    return pvtf_comparator_circuit(xyz, params)

# ==================== 5. 并行入口 ====================

def run_one_xyz_task(args):
    xyz, wlf_values = args
    res = pvtf_comparator_circuit(xyz, wlf_values)
    return {
        "XYZ": xyz,
        "Corner": CORNER_MAP.get(int(xyz[0]), "tt_lib"),
        "VDD(V)": VDD_MAP.get(int(xyz[1]), 3.3),
        "Temp(C)": TEMP_MAP.get(int(xyz[2]), 27),
        "Input_Noise(uV)": float(res[0]),
        "Offset(uV)": float(res[1]),
        "Power(uW)": float(res[2]),
    }

if __name__ == "__main__":
    
    # 采用 my_comparator.py 的参数格式：
    # [W, L, NF] 8组 + [c0]
    wlf_raw = [
        # 1. Input Pair (增大 gm 压噪声)
        3.0e-6, 60e-9, 12,    
        # 2. Tail (适度减小限制峰值电流)
        0.5e-6, 60e-9, 2,     
        # 3. N-Latch (瘦身寄生)
        0.5e-6, 60e-9, 2,     
        # 4. P-Latch 
        0.5e-6, 60e-9, 2,     
        # 5. Reset PMOS (瘦身寄生)
        0.5e-6, 60e-9, 1,     
        # 6. Load Switch
        0.5e-6, 60e-9, 1,     
        # 7. Output NMOS
        0.5e-6, 60e-9, 1,     
        # 8. Output PMOS
        0.5e-6, 60e-9, 1,     
        # 9. c0 锁死小电容
        60e-15                
    ]
    
    # 生成 combinations
    xyz_list = [f"{x}{y}{z}" for x, y, z in itertools.product("01234", "012", "012")]
    
    print(f"=== 开始并行仿真 {len(xyz_list)} 个 Corner ===")
    start_time = time.time()
    results_data = []
    
    max_workers = int(os.environ.get("PVTF_MAX_WORKERS", "8"))
    max_workers = max(1, min(max_workers, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_dict = {
            executor.submit(run_one_xyz_task, (xyz, wlf_raw)): xyz 
            for xyz in xyz_list
        }
        
        for future in as_completed(future_dict):
            xyz = future_dict[future]
            try:
                r = future.result()
                results_data.append(r)
                print(
                    f"[{xyz}] Ofst={r['Offset(uV)']:.6f}, "
                    f"Pwr={r['Power(uW)']:.6f}, "
                    f"Noise={r['Input_Noise(uV)']:.6f}"
                )
            except Exception as e:
                print(f"[{xyz}] 任务异常: {e}")

    timestamp = datetime.now().strftime('%m%d_%H%M')
    csv_filename = f"Comparator_PVT_{timestamp}.csv"
    pd.DataFrame(results_data).sort_values(by="XYZ").to_csv(csv_filename, index=False)
    
    print(f"\n=== 全部完成，耗时 {time.time() - start_time:.1f} 秒 ===")
    print(f"结果已保存至: {csv_filename}")
