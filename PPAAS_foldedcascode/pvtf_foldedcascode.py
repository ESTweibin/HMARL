# 文件名: pvtf_foldedcascode.py
from numpy import abs as np_abs
from inform import Error, comment
from psf_utils import PSF
import subprocess
import numpy as np
import random
import os
import re
import shutil
import time
import uuid
from scipy.interpolate import interp1d

FAIL_RESULT = [0.0, 0.0, 0.0, 0.0]

# ================== PVT 映射表 ==================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP   = {0: -45,  1:  27,  2: 125}

# ================== 路径配置 ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ABS_MODEL    = "/home/wjfan/Yingbang_test/mymodel/foldedcascode/T65ANALOG/models/spectre/toplevel.scs"
NETLIST_ORIG = "/home/wjfan/Yingbang_test/mymodel/foldedcascode/pvtf_foldedcascode_yueshu_2.scs"
PROCESS_DIR  = "/home/wjfan/Yingbang_test/mymodel/foldedcascode/process_foldedcascode_5.28"

# 每次仿真使用唯一子目录，避免 raw_{xyz} 复用导致 rmtree 冲突
RUNS_DIR = os.path.join(PROCESS_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)

KEEP_RAW = False
KEEP_FAILED_ONLY = True
EXTRACT_LOG_FILE = os.path.join(PROCESS_DIR, "extract_debug.log")

AHDL_CACHE_DIR = os.path.join(PROCESS_DIR, "ahdl_cache")
os.makedirs(AHDL_CACHE_DIR, exist_ok=True)


def _append_extract_log(msg: str):
    try:
        os.makedirs(PROCESS_DIR, exist_ok=True)
        with open(EXTRACT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(msg.rstrip("\n") + "\n")
    except Exception:
        pass


def _make_unique_tag(xyz: str) -> str:
    return f"{xyz}_pid{os.getpid()}_{int(time.time() * 1e6)}_{uuid.uuid4().hex[:8]}"


def _safe_rmtree(path: str, retries: int = 5, delay: float = 0.2) -> None:
    """NFS / spectre 可能残留文件，重试删除避免训练中断。"""
    if not path or not os.path.exists(path):
        return
    for attempt in range(retries):
        try:
            shutil.rmtree(path, ignore_errors=False)
            if not os.path.exists(path):
                return
        except OSError as e:
            if attempt == retries - 1:
                shutil.rmtree(path, ignore_errors=True)
                _append_extract_log(f"WARN rmtree_fallback path={path} err={e}")
                return
            time.sleep(delay * (attempt + 1))


def _cleanup_ahdl_temp_files(search_dirs, move_to=None, delete=False):
    try:
        import glob
    except Exception:
        return

    # 方案B：每轮结束清理临时目录（含 ahdlSimDB / netlist_*）
    patterns = [
        "Temporary_File_*.ahdlSimDB",
        "Temporary_File_*.ahdlSimDB/*",
        "*.ahdlSimDB",
        "*.ahdlSimDB/*",
        "ahdlSimDB",
        "ahdlSimDB/*",
        "netlist_*",
    ]

    visited = set()

    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for pat in patterns:
            for p in glob.glob(os.path.join(d, pat)):
                target = p

                # 如果命中的是 ahdlSimDB 子项，提升到库目录本身再处理
                parent = os.path.dirname(target)
                if os.path.basename(parent).endswith(".ahdlSimDB") or os.path.basename(parent) == "ahdlSimDB":
                    target = parent

                if not os.path.exists(target):
                    continue

                # 避免重复处理同一路径
                key = os.path.abspath(target)
                if key in visited:
                    continue
                visited.add(key)

                try:
                    if delete:
                        if os.path.isdir(target):
                            shutil.rmtree(target, ignore_errors=True)
                        else:
                            os.remove(target)
                        continue

                    if move_to:
                        os.makedirs(move_to, exist_ok=True)
                        base = os.path.basename(target)
                        dst = os.path.join(move_to, base)
                        if os.path.exists(dst):
                            dst = os.path.join(move_to, f"{base}_{int(time.time()*1000)}_{random.randint(0,9999)}")
                        shutil.move(target, dst)
                except Exception:
                    pass


def parse_value(s):
    s = str(s).strip().lower()
    if not s or s in ['none', '0']:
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
    result = num * multipliers.get(unit, 1.0)
    return f"{result:.15g}"


def replace_parameters_block(lines, param_map):
    new_lines = []
    in_params = False
    param_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("parameters"):
            in_params = True
            content = line.split("parameters", 1)[1] if "parameters" in line else ""
            param_lines.append(content)
            continue

        if in_params:
            param_lines.append(line)
            if not stripped.endswith("\\"):
                full_content = "".join(param_lines)
                full_content = re.sub(r'\\\s*\n', ' ', full_content)
                full_content = re.sub(r'\s+', ' ', full_content).strip()

                matches = re.findall(r'([a-zA-Z0-9_]+)=([^ \t\n]+)', full_content)
                new_params = []
                for name, old_val in matches:
                    if name == "VDD":
                        continue
                    new_val = param_map.get(name, old_val)
                    new_params.append(f"{name}={new_val}")

                if not any(name == "AVDD" for name, _ in matches):
                    new_params.append(f"AVDD={param_map.get('AVDD', '3.3')}")

                new_line = "parameters " + " ".join(new_params) + "\n"
                new_lines.append(new_line)

                in_params = False
                param_lines = []
            continue

        new_lines.append(line)

    if not any(line.strip().startswith("parameters") for line in lines):
        new_params = [f"{k}={v}" for k, v in param_map.items() if k != "VDD"]
        new_lines.insert(0, "parameters " + " ".join(new_params) + "\n")

    return new_lines


def Calculate_amplifier_performance(raw_dir, sim_time):
    ac_file = os.path.join(raw_dir, "ac.ac")
    dc_file = os.path.join(raw_dir, "dcOp.dc")

    if not os.path.exists(ac_file) or not os.path.exists(dc_file):
        _append_extract_log(f"ERROR missing_files ac={ac_file} dc={dc_file}")
        return FAIL_RESULT.copy()
    if os.path.getmtime(ac_file) < sim_time or os.path.getmtime(dc_file) < sim_time:
        _append_extract_log(f"WARN stale_files ac={ac_file} dc={dc_file}")
        return FAIL_RESULT.copy()

    gain_db = gbw_mhz = pm_deg = 0.0
    try:
        ac = PSF(ac_file, sep=":")
        freq = np.asarray(ac.get_sweep().abscissa, dtype=float)

        vout = np.asarray(ac.get_signal("VOUTA").ordinate)
        vin = None
        for in_key in ["VINA", "/VINA", "VIN", "/VIN", "VIP", "/VIP"]:
            try:
                vin = np.asarray(ac.get_signal(in_key).ordinate)
                break
            except Exception:
                pass

        if vin is not None and len(vin) == len(vout):
            with np.errstate(divide='ignore', invalid='ignore'):
                tf = vout / vin
                gain_db_vec = 20.0 * np.log10(np_abs(tf))
                phase_deg_vec = np.rad2deg(np.unwrap(np.angle(tf)))
            gain_mode = "vout_over_vin"
        else:
            with np.errstate(divide='ignore', invalid='ignore'):
                gain_db_vec = 20.0 * np.log10(np_abs(vout))
                phase_deg_vec = np.rad2deg(np.unwrap(np.angle(vout)))
            gain_mode = "vout_abs"

        valid = np.isfinite(freq) & np.isfinite(gain_db_vec) & np.isfinite(phase_deg_vec)
        freq = freq[valid]
        gain_db_vec = gain_db_vec[valid]
        phase_deg_vec = phase_deg_vec[valid]

        if len(freq) < 3:
            _append_extract_log(f"FAIL ac_extract insufficient_points n={len(freq)}")
            return FAIL_RESULT.copy()

        sort_idx = np.argsort(freq)
        freq = freq[sort_idx]
        gain_db_vec = gain_db_vec[sort_idx]
        phase_deg_vec = phase_deg_vec[sort_idx]

        idx_1k = int(np.argmin(np.abs(freq - 1e3)))
        gain_db = float(gain_db_vec[idx_1k])

        gbw_hz = None
        cross_idx = np.where((gain_db_vec[:-1] >= 0.0) & (gain_db_vec[1:] < 0.0))[0]
        if len(cross_idx) > 0:
            i = int(cross_idx[0])
            f1, f2 = float(freq[i]), float(freq[i + 1])
            g1, g2 = float(gain_db_vec[i]), float(gain_db_vec[i + 1])
            if g2 != g1:
                gbw_hz = f1 + (0.0 - g1) * (f2 - f1) / (g2 - g1)
            else:
                gbw_hz = f1
            gbw_mhz = float(max(gbw_hz, 0.0) / 1e6)
        else:
            gbw_mhz = 0.0

        if gbw_hz is not None:
            phase_at_gbw = float(np.interp(gbw_hz, freq, phase_deg_vec))
            pm_deg = float(180.0 + phase_at_gbw)
            while pm_deg <= 0.0:
                pm_deg += 360.0
            while pm_deg > 360.0:
                pm_deg -= 360.0
        else:
            pm_deg = 0.0

        _append_extract_log(
            f"OK ac_extract mode={gain_mode} n={len(freq)} f0={freq[0]:.6g} fN={freq[-1]:.6g} "
            f"gain_1k={gain_db:.3f}dB gbw={gbw_mhz:.6g}MHz pm={pm_deg:.3f}deg"
        )

    except Exception as e:
        _append_extract_log(f"FAIL ac_exception err={e}")
        gain_db = gbw_mhz = pm_deg = 0.0

    try:
        dc = PSF(dc_file, sep=":")
        i_vdd = dc.get_signal("V0:p").ordinate
        v_vdd = dc.get_signal("AVDD").ordinate
        if hasattr(i_vdd, 'magnitude'):
            i_vdd = i_vdd.magnitude
        if hasattr(v_vdd, 'magnitude'):
            v_vdd = v_vdd.magnitude
        power_uw = float(np_abs(i_vdd) * v_vdd * 1e6)
        if not np.isfinite(power_uw):
            power_uw = 0.0
    except Exception as e:
        _append_extract_log(f"FAIL dc_power_exception err={e}")
        power_uw = 0.0

    return [float(gain_db), float(gbw_mhz), float(pm_deg), float(power_uw)]


def pvtf_foldedcascode_circuit(xyz, wlf_values):
    if len(xyz) != 3 or not xyz.isdigit():
        raise ValueError("xyz 必须是 3 位数字字符串，如 '012'")
    x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])
    if x not in CORNER_MAP or y not in VDD_MAP or z not in TEMP_MAP:
        raise ValueError(f"非法 xyz: {xyz}")

    corner = CORNER_MAP[x]
    vdd = VDD_MAP[y]
    temp = TEMP_MAP[z]

    wlf_values = [parse_value(v) for v in wlf_values]
    VDD_val, C1, R1, R2 = vdd, wlf_values[1], wlf_values[2], wlf_values[3]
    transistor_params = wlf_values[4:]

    tag = _make_unique_tag(xyz)
    work_dir = os.path.join(RUNS_DIR, f"job_{tag}")
    raw_dir = os.path.join(work_dir, "raw")
    netlist_temp = os.path.join(work_dir, f"netlist_{tag}.scs")
    log_file = os.path.join(work_dir, f"spectre_{tag}.out")
    os.makedirs(raw_dir, exist_ok=True)

    try:
        with open(NETLIST_ORIG, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"读取原始网表失败: {e}")
        _safe_rmtree(work_dir)
        return FAIL_RESULT.copy()

    param_map = {
        "AVDD": parse_value(VDD_val), "C1": C1, "R1": R1, "R2": R2
    }
    for i in range(17):
        idx = i + 1
        param_map[f"w{idx}"] = transistor_params[i*3]
        param_map[f"l{idx}"] = transistor_params[i*3+1]
        param_map[f"f{idx}"] = transistor_params[i*3+2]

    new_lines = replace_parameters_block(lines, param_map)

    abs_model = "/home/wjfan/T65ANALOG/models/spectre/toplevel.scs"
    old_path = "/home/wjfan/T65ANALOG/models/spectre/toplevel.scs"

    new_lines_with_fixes = []
    temp_str = str(temp)
    in_simulator_options = False
    simulator_options_lines = []
    has_ac_analysis = False

    for line in new_lines:
        stripped = line.strip()

        if stripped.startswith("include"):
            if old_path in line:
                line = line.replace(f'"{old_path}"', f'"{abs_model}"')
                line = re.sub(r'section=[a-zA-Z0-9_]+', f'section={corner}', line)

        if "V0 (AVDD AVSS)" in line and "dc=VDD" in line:
            line = line.replace("dc=VDD", "dc=AVDD")

        if stripped.startswith("simulatorOptions options"):
            in_simulator_options = True
            simulator_options_lines.append(line)
            continue
        if in_simulator_options:
            simulator_options_lines.append(line)
            if not stripped.endswith("\\") and stripped:
                full_content = "".join(simulator_options_lines)
                full_content = re.sub(r'\\\s*\n', ' ', full_content)
                full_content = re.sub(r'\s+', ' ', full_content).strip()
                full_content = re.sub(r'\boptions\b', '', full_content, flags=re.IGNORECASE)
                full_content = re.sub(r'\b(reltol|vabstol|iabstol|temp|tnom|psfversion|scalem|scale|gmin|rforce)\s*=\s*[^ \t\n]+', '', full_content, flags=re.IGNORECASE)
                full_content = re.sub(r'\s+', ' ', full_content).strip()
                full_content = f"simulatorOptions options psfversion=\"1.1.0\" reltol=1e-3 vabstol=1e-6 iabstol=1e-12 temp={temp_str} tnom={temp_str} scalem=1.0 scale=1.0 gmin=1e-12 rforce=1"
                new_lines_with_fixes.append(full_content + "\n")
                in_simulator_options = False
                simulator_options_lines = []
                continue
            continue

        if stripped.startswith("ac "):
            has_ac_analysis = True

        new_lines_with_fixes.append(line)

    if not in_simulator_options and not simulator_options_lines:
        new_lines_with_fixes.insert(0, f"simulatorOptions options psfversion=\"1.1.0\" reltol=1e-3 vabstol=1e-6 iabstol=1e-12 temp={temp_str} tnom={temp_str} scalem=1.0 scale=1.0 gmin=1e-12 rforce=1\n")
    elif simulator_options_lines:
        full_content = "".join(simulator_options_lines)
        full_content = re.sub(r'\\\s*\n', ' ', full_content)
        full_content = re.sub(r'\s+', ' ', full_content).strip()
        full_content = re.sub(r'\boptions\b', '', full_content, flags=re.IGNORECASE)
        full_content = re.sub(r'\b(reltol|vabstol|iabstol|temp|tnom|psfversion|scalem|scale|gmin|rforce)\s*=\s*[^ \t\n]+', '', full_content, flags=re.IGNORECASE)
        full_content = re.sub(r'\s+', ' ', full_content).strip()
        full_content = f"simulatorOptions options psfversion=\"1.1.0\" reltol=1e-3 vabstol=1e-6 iabstol=1e-12 temp={temp_str} tnom={temp_str} scalem=1.0 scale=1.0 gmin=1e-12 rforce=1"
        new_lines_with_fixes.append(full_content + "\n")

    new_lines = new_lines_with_fixes

    if not any("save" in l.lower() for l in new_lines):
        new_lines.append("save V(VOUTA) I(V0:p)\n")
    if not has_ac_analysis:
        new_lines.append("ac ac start=1 stop=1e9 dec=10\n")

    try:
        with open(netlist_temp, 'w') as f:
            f.writelines(new_lines)
    except Exception as e:
        print(f"写入临时网表失败: {e}")
        _safe_rmtree(work_dir)
        return FAIL_RESULT.copy()

    sim_time = time.time()
    sim_cmd = [
        "spectre",
        "+log", log_file,
        "-format", "psfascii",
        netlist_temp,
        "-raw", raw_dir,
        "-64"
    ]

    success = True
    try:
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(
                sim_cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                shell=False,
            )
            ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Spectre exited with code {ret}")
    except Exception as e:
        _append_extract_log(f"FAIL spectre_run err={e} log={log_file}")
        success = False
        _cleanup_ahdl_temp_files(
            search_dirs=[os.getcwd(), PROCESS_DIR, work_dir],
            move_to=(AHDL_CACHE_DIR if KEEP_RAW else None),
            delete=(not KEEP_RAW)
        )
        # 方案B：失败也清理本轮工作目录，避免临时目录累积
        _safe_rmtree(work_dir)
        return FAIL_RESULT.copy()

    result = Calculate_amplifier_performance(raw_dir, sim_time)
    _cleanup_ahdl_temp_files(
        search_dirs=[os.getcwd(), PROCESS_DIR, work_dir],
        move_to=(AHDL_CACHE_DIR if KEEP_RAW else None),
        delete=(not KEEP_RAW)
    )

    # 方案B：成功后也清理本轮工作目录，避免临时目录累积
    _safe_rmtree(work_dir)

    return result


# ================== 批量并行测试 ==================
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import pandas as pd
from datetime import datetime


def run_one_xyz(xyz_str):
    try:
        result = pvtf_foldedcascode_circuit(xyz_str, wlf_raw)
        gain, gbw, pm, power = result
        return {
            "XYZ": xyz_str,
            "Corner": CORNER_MAP[int(xyz_str[0])],
            "VDD(V)": VDD_MAP[int(xyz_str[1])],
            "Temp(°C)": TEMP_MAP[int(xyz_str[2])],
            "Gain(dB)": round(gain, 2),
            "GBW(MHz)": round(gbw, 2),
            "PM(°)": round(pm, 1),
            "Power(µW)": round(power, 1),
            "Status": "Success"
        }
    except Exception as e:
        print(f"× {xyz_str} 仿真失败: {e}")
        return {
            "XYZ": xyz_str,
            "Corner": "Error",
            "VDD(V)": 0, "Temp(°C)": 0,
            "Gain(dB)": 0, "GBW(MHz)": 0, "PM(°)": 0, "Power(µW)": 0,
            "Status": f"Failed: {e}"
        }


if __name__ == '__main__':
    wlf_raw = [
        '3.3', '203.49f', '30.28K', '841',
        '350n','7u','1', '500n','500n','1', '3500n','7u','1', '1u','2u','1',
        '500n','3u','1', '500n','1u','1', '500n','3u','1', '3.5u','1.5u','4',
        '8u','2u','2', '2u','500n','4', '2u','500n','1', '500n','100n','2',
        '1u','2u','4', '2u','500n','20', '1u','2u','7', '500n','500n','4', '8u','2u','2'
    ]

    xyz_list = [f"{x}{y}{z}" for x, y, z in itertools.product("01234", "012", "012")]
    total = len(xyz_list)
    print(f"开始并行仿真 {total} 个 corner：{xyz_list}")

    results = []
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        future_to_xyz = {executor.submit(run_one_xyz, xyz): xyz for xyz in xyz_list}
        for future in as_completed(future_to_xyz):
            results.append(future.result())

    df = pd.DataFrame(results)
    timestamp = datetime.now().strftime("%m%d_%H%M")
    excel_file = f"foldedcascode_PVT_{timestamp}.xlsx"
    csv_file   = f"foldedcascode_PVT_{timestamp}.csv"
    df.to_excel(excel_file, index=False)
    df.to_csv(csv_file, index=False)

    elapsed = time.time() - start_time
    print(f"\n所有仿真完成！共耗时 {elapsed:.1f} 秒（平均 {elapsed/total:.1f}s/点）")
    print(f"   → {excel_file}")
    print(f"   → {csv_file}")
