# 文件名: pvtf_foldedcascode_yueshu_2.py
import os
import re
import shutil
import time
import uuid
import itertools
import errno
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.interpolate import interp1d
from concurrent.futures import ProcessPoolExecutor, as_completed
from psf_utils import PSF
import subprocess

# ==================== 1. PVT 映射表与路径配置 ====================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP = {0: -45, 1: 27}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NETLIST_ORIG = os.path.join(BASE_DIR, "pvtf_foldedcascode_yueshu_2.scs")
PROCESS_DIR = os.path.join(BASE_DIR, "process_foldedcascode")
RUNS_DIR = os.path.join(PROCESS_DIR, "runs")

# 工艺模型路径（与 comparator 风格一致，固定绝对路径）
ABS_MODEL = "/home/wjfan/PDK/T65ANALOG/models/spectre/toplevel.scs"

os.makedirs(RUNS_DIR, exist_ok=True)
KEEP_RAW = False

# AHDL 编译在并行下容易冲突（VACOMP-1008 / file too short），默认串行化 Spectre 调用
SERIALIZE_SPECTRE = True
SPECTRE_LOCK_FILE = os.path.join(PROCESS_DIR, ".spectre_ahdl.lock")

# 失败仿真回退值：Gain/GBW/PM 给极差，Power 给极大
FAIL_RESULT = [-1e6, 0.0, 0.0, 1e9]

# 同进程内最近一次 Spectre 启动统计（父进程经返回值汇总；勿指望跨进程全局同步）
_LAST_SPECTRE_LAUNCHES = 0
_LAST_SPECTRE_RETRIES = 0


def get_last_spectre_launch_stats():
    """返回 (launches, retries)。retries=同一 design×PVT 内 AHDL 额外启动次数。"""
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


def _log_sim_fail(xyz, stage, err=None, log_file=None):
    msg = f"仿真失败 | PVT={xyz} | 阶段={stage}"
    if err is not None:
        msg += f" | 错误={err}"
    if log_file:
        msg += f" | 日志={log_file}"
    print(msg)


# ==================== 2. 工具函数区 ====================
def parse_value(s):
    """spectre 单位转换"""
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
        "f": 1e-15,
        "p": 1e-12,
        "n": 1e-9,
        "u": 1e-6,
        "m": 1e-3,
        "k": 1e3,
        "meg": 1e6,
        "g": 1e9,
    }
    val = num * multipliers.get(unit, 1.0)
    return f"{val:.15g}"


def replace_parameters_block(lines, param_map):
    """智能更新网表中的 parameters 定义（支持续行）。"""
    new_lines = []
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

                current_params.update(update_map)
                new_param_str = " ".join([f"{k}={v}" for k, v in current_params.items()])

                # 每5个参数换一行
                param_items = new_param_str.split(" ")
                formatted_lines = []
                for i in range(0, len(param_items), 5):
                    chunk = " ".join(param_items[i : i + 5])
                    if i + 5 < len(param_items):
                        formatted_lines.append(f"    {chunk} \\")
                    else:
                        formatted_lines.append(f"    {chunk}")

                new_lines.append("parameters \\\n" + "\n".join(formatted_lines) + "\n")
            continue

        new_lines.append(line)

    if not params_found:
        new_param_str = " ".join([f"{k}={v}" for k, v in update_map.items()])
        new_lines.insert(0, f"parameters {new_param_str}\n")

    return new_lines


def _make_unique_tag(xyz: str) -> str:
    short_hash = uuid.uuid4().hex[:6]
    return f"{xyz}_{short_hash}"


class _SimpleFileLock:
    def __init__(self, lock_path, retry_interval=0.2):
        self.lock_path = lock_path
        self.retry_interval = retry_interval
        self.fd = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
        while True:
            try:
                self.fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self.fd, str(os.getpid()).encode("utf-8", errors="ignore"))
                return self
            except OSError as e:
                if e.errno == errno.EEXIST:
                    time.sleep(self.retry_interval)
                    continue
                raise

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
        finally:
            try:
                if os.path.exists(self.lock_path):
                    os.remove(self.lock_path)
            except Exception:
                pass


def run_spectre_command(cmd, log_file, cwd=None):
    env = os.environ.copy()

    def _run_once():
        with open(log_file, "w") as log:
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

    if SERIALIZE_SPECTRE:
        with _SimpleFileLock(SPECTRE_LOCK_FILE):
            _run_once()
    else:
        _run_once()


def _sanitize_result(result):
    vals = np.array(result, dtype=float).flatten()
    if vals.shape[0] < 4:
        return FAIL_RESULT.copy()
    if not np.all(np.isfinite(vals[:4])):
        return FAIL_RESULT.copy()

    gain, gbw, pm, power = vals[:4]
    if power < 0 or gbw < 0:
        return FAIL_RESULT.copy()

    # 给出宽松但合理的物理区间检查
    if pm < -360 or pm > 3600:
        return FAIL_RESULT.copy()

    return [float(gain), float(gbw), float(pm), float(power)]


def _extract_last_log_lines(log_file, n=80):
    try:
        if not log_file or (not os.path.exists(log_file)):
            return ""
        with open(log_file, "r", errors="ignore") as f:
            lines = f.readlines()
        return "".join(lines[-n:])
    except Exception:
        return ""


# ==================== 3. 核心性能提取函数 ====================
def Calculate_foldedcascode_performance(raw_dir):
    """提取: Gain(dB), GBW(MHz), PM(deg), Power(uW)"""
    ac_file = os.path.join(raw_dir, "ac.ac")
    dc_file = os.path.join(raw_dir, "dcOp.dc")

    gain_db = np.nan
    gbw_mhz = np.nan
    pm_deg = np.nan
    power_uw = np.nan

    # ------ 1) AC 提取 ------
    if os.path.exists(ac_file):
        try:
            ac = PSF(ac_file, sep=":")
            freq = ac.get_sweep().abscissa

            try:
                vout = ac.get_signal("VOUTA").ordinate
            except Exception:
                vout = ac.get_signal("/VOUTA").ordinate

            vout_db = 20 * np.log10(np.abs(vout) + 1e-30)

            # 1kHz 小信号增益
            idx_1k = int(np.argmin(np.abs(freq - 1e3)))
            gain_db = float(vout_db[idx_1k])

            # GBW: 0dB 交越
            sort_idx = np.argsort(freq)
            freq_sorted = np.array(freq)[sort_idx]
            vout_db_sorted = np.array(vout_db)[sort_idx]

            if np.max(vout_db_sorted) > 0 and np.min(vout_db_sorted) < 0:
                f0 = interp1d(vout_db_sorted, freq_sorted, kind="linear", fill_value="extrapolate")
                gbw_hz = float(f0(0.0))
                gbw_mhz = gbw_hz / 1e6

                phase = np.angle(vout, deg=True)
                phase_sorted = np.array(phase)[sort_idx]
                f_phase = interp1d(freq_sorted, phase_sorted, kind="linear", fill_value="extrapolate")
                phase_at_gbw = float(f_phase(gbw_hz))
                pm_deg = 180.0 + phase_at_gbw
                if pm_deg <= 0:
                    pm_deg += 360.0
            else:
                gbw_mhz = 0.0
                pm_deg = 0.0

        except Exception as e:
            _log_sim_fail("---", "extract-ac", e)

    # ------ 2) DC 提取功耗 ------
    if os.path.exists(dc_file):
        try:
            dc = PSF(dc_file, sep=":")
            try:
                i_vdd = dc.get_signal("V0:p").ordinate
            except Exception:
                i_vdd = dc.get_signal("/V0/PLUS").ordinate

            try:
                v_vdd = dc.get_signal("AVDD").ordinate
            except Exception:
                v_vdd = np.array([3.3])

            i_val = float(np.abs(np.array(i_vdd).reshape(-1)[0]))
            v_val = float(np.array(v_vdd).reshape(-1)[0])
            power_uw = i_val * v_val * 1e6
        except Exception as e:
            _log_sim_fail("---", "extract-dc", e)

    return [gain_db, gbw_mhz, pm_deg, power_uw]


# ==================== 4. 主仿真流程函数 ====================
def pvtf_foldedcascode_circuit(xyz, params):
    """
    输入参数格式（推荐）:
    [VDD占位, C1, R1, R2, (w1,l1,f1)...(w17,l17,f17)]

    其中实际仿真电源由 xyz 映射覆盖；VDD 占位仅用于兼容上层参数向量。
    """
    _set_spectre_launch_stats(0, 0)
    if len(xyz) != 3 or (not str(xyz).isdigit()):
        raise ValueError(f"xyz 非法: {xyz}")

    x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])
    corner_name = CORNER_MAP.get(x, "tt_lib")
    vdd_val = VDD_MAP.get(y, 3.3)
    temp_val = TEMP_MAP.get(z, 27)

    params = np.array(params, dtype=object).flatten().tolist()

    # 兼容两种长度:
    # 55维: [VDD占位, C1, R1, R2, 17*(W,L,NF)]
    # 54维: [C1, R1, R2, 17*(W,L,NF)]
    if len(params) == 55:
        c1 = parse_value(params[1])
        r1 = parse_value(params[2])
        r2 = parse_value(params[3])
        trans = params[4:]
    elif len(params) == 54:
        c1 = parse_value(params[0])
        r1 = parse_value(params[1])
        r2 = parse_value(params[2])
        trans = params[3:]
    else:
        _log_sim_fail(xyz, "param-length", f"len(params)={len(params)}")
        return FAIL_RESULT.copy()

    if len(trans) < 51:
        _log_sim_fail(xyz, "param-trans", f"transistor params too short: {len(trans)}")
        return FAIL_RESULT.copy()

    def _safe_nf(v):
        return str(int(np.clip(int(round(float(v))), 1, 20)))

    tag = _make_unique_tag(xyz)
    work_dir = os.path.join(RUNS_DIR, f"job_{tag}")
    raw_dir = os.path.join(work_dir, "raw")
    netlist_final = os.path.join(work_dir, "input.scs")
    log_file = os.path.join(work_dir, "spectre.out")

    os.makedirs(raw_dir, exist_ok=True)

    # 关键：每个任务使用独立 ahdlSimDB，避免并行编译 bsource 互相覆盖
    ahdl_sim_db = os.path.join(work_dir, "input.ahdlSimDB")
    if os.path.exists(ahdl_sim_db):
        shutil.rmtree(ahdl_sim_db, ignore_errors=True)

    # 1) 构建参数映射
    param_map = {
        "AVDD": parse_value(vdd_val),
        "C1": c1,
        "R1": r1,
        "R2": r2,
    }

    for i in range(17):
        b = i * 3
        param_map[f"w{i + 1}"] = parse_value(trans[b])
        param_map[f"l{i + 1}"] = parse_value(trans[b + 1])
        param_map[f"f{i + 1}"] = _safe_nf(trans[b + 2])

    # 2) 读取并修改网表
    try:
        if not os.path.exists(NETLIST_ORIG):
            _log_sim_fail(xyz, "netlist-missing", f"missing file: {NETLIST_ORIG}")
            return FAIL_RESULT.copy()

        with open(NETLIST_ORIG, "r") as f:
            lines = f.readlines()

        lines = replace_parameters_block(lines, param_map)

        final_lines = []
        for line in lines:
            # include + section 修正
            if "toplevel.scs" in line and "include" in line:
                line = re.sub(r'include\s+".*toplevel\.scs"', f'include "{ABS_MODEL}"', line)
                line = re.sub(r"section=[a-zA-Z0-9_]+", f"section={corner_name}", line)

            # 温度修正
            if "simulatorOptions" in line:
                line = re.sub(r"temp=[^ \t\n]+", f"temp={temp_val}", line)
                line = re.sub(r"tnom=[^ \t\n]+", f"tnom={temp_val}", line)

            # AVDD 电源源语句兼容
            if "V0 (AVDD AVSS)" in line and "dc=VDD" in line:
                line = line.replace("dc=VDD", "dc=AVDD")

            final_lines.append(line)

        with open(netlist_final, "w") as f:
            f.writelines(final_lines)

    except Exception as e:
        _log_sim_fail(xyz, "netlist-processing", e)
        return FAIL_RESULT.copy()

    # 3) 调用 spectre
    # 计数口径：一次 design×PVT 评估尝试在上层计 1；此处另记实际 Spectre 启动。
    # AHDL 重试的额外启动由父进程经 get_last_spectre_launch_stats / 返回值汇总到
    # spectre_retry_launches，不得在子进程悄悄改无法同步的全局计数器。
    cmd = [
        "spectre",
        "-64",
        "+aps",
        "-va,forcecompile",
        "+log",
        log_file,
        "-format",
        "psfascii",
        netlist_final,
        "-raw",
        raw_dir,
    ]

    spectre_launches = 0
    spectre_retries = 0
    _set_spectre_launch_stats(0, 0)

    try:
        run_spectre_command(cmd, log_file, cwd=work_dir)
        spectre_launches = 1
        _set_spectre_launch_stats(spectre_launches, spectre_retries)
    except Exception as e:
        spectre_launches = 1
        _set_spectre_launch_stats(spectre_launches, spectre_retries)
        _log_sim_fail(xyz, "spectre", e, log_file)
        tail = _extract_last_log_lines(log_file, n=120)
        if tail:
            print("----- Spectre日志末尾(120行) -----")
            print(tail)
            print("----- Spectre日志末尾结束 -----")

        # 若出现 ahdlcmi 文件损坏/接口不匹配，清理本地编译缓存并重试一次
        if ("VACOMP-1010" in tail) or ("file too short" in tail) or ("SFE-385" in tail):
            try:
                shutil.rmtree(ahdl_sim_db, ignore_errors=True)
                print(f"检测到AHDL编译缓存异常，已清理并重试 | PVT={xyz}")
                run_spectre_command(cmd, log_file, cwd=work_dir)
                spectre_launches = 2
                spectre_retries = 1
                _set_spectre_launch_stats(spectre_launches, spectre_retries)
            except Exception as e2:
                spectre_launches = 2
                spectre_retries = 1
                _set_spectre_launch_stats(spectre_launches, spectre_retries)
                _log_sim_fail(xyz, "spectre-retry", e2, log_file)
                tail2 = _extract_last_log_lines(log_file, n=120)
                if tail2:
                    print("----- Spectre重试日志末尾(120行) -----")
                    print(tail2)
                    print("----- Spectre重试日志末尾结束 -----")
                return FAIL_RESULT.copy()
        else:
            return FAIL_RESULT.copy()

    # 4) 提取结果
    result = Calculate_foldedcascode_performance(raw_dir)
    sanitized = _sanitize_result(result)
    if sanitized == FAIL_RESULT:
        _log_sim_fail(xyz, "result-sanitize", f"raw_result={result}")

    if not KEEP_RAW:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

    _set_spectre_launch_stats(spectre_launches, spectre_retries)
    return sanitized


def pvtf_foldedcascode_circuit_compat(xyz, params):
    """兼容长度 55(含VDD占位)/54(不含VDD占位) 的参数格式。"""
    return pvtf_foldedcascode_circuit(xyz, params)


# ==================== 5. 并行入口（测试用） ====================
def run_one_xyz_task(args):
    xyz, params = args
    res = pvtf_foldedcascode_circuit_compat(xyz, params)
    return {
        "XYZ": xyz,
        "Corner": CORNER_MAP.get(int(xyz[0])),
        "VDD(V)": VDD_MAP.get(int(xyz[1])),
        "Temp(C)": TEMP_MAP.get(int(xyz[2])),
        "Gain(dB)": float(res[0]),
        "GBW(MHz)": float(res[1]),
        "PM(deg)": float(res[2]),
        "Power(uW)": float(res[3]),
    }


if __name__ == "__main__":
    # 参考参数（与旧文件一致）
    wlf_raw = [
        "3.3",
        "203.49f",
        "30.28K",
        "841",
        "350n", "7u", "1",
        "500n", "500n", "1",
        "3500n", "7u", "1",
        "1u", "2u", "1",
        "500n", "3u", "1",
        "500n", "1u", "1",
        "500n", "3u", "1",
        "3.5u", "1.5u", "4",
        "8u", "2u", "2",
        "2u", "500n", "4",
        "2u", "500n", "1",
        "500n", "100n", "2",
        "1u", "2u", "4",
        "2u", "500n", "20",
        "1u", "2u", "7",
        "500n", "500n", "4",
        "8u", "2u", "2",
    ]

    # 仅跑 30 个 PVT：5(工艺角) × 3(VDD) × 2(温度:-45/27)
    xyz_list = [f"{x}{y}{z}" for x, y, z in itertools.product("01234", "012", "01")]

    print(f"=== 开始并行仿真 {len(xyz_list)} 个 Corner ===")
    start_time = time.time()
    results_data = []

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        future_dict = {
            executor.submit(run_one_xyz_task, (xyz, wlf_raw)): xyz for xyz in xyz_list
        }

        for future in as_completed(future_dict):
            xyz = future_dict[future]
            try:
                r = future.result()
                results_data.append(r)
                print(
                    f"[{xyz}] Gain={r['Gain(dB)']:.4f}, "
                    f"GBW={r['GBW(MHz)']:.4f}, "
                    f"PM={r['PM(deg)']:.4f}, "
                    f"Power={r['Power(uW)']:.4f}"
                )
            except Exception as e:
                print(f"[{xyz}] 任务异常: {e}")

    timestamp = datetime.now().strftime("%m%d_%H%M")
    csv_filename = f"FoldedCascode_PVT_{timestamp}.csv"
    pd.DataFrame(results_data).sort_values(by="XYZ").to_csv(csv_filename, index=False)

    print(f"\n=== 全部完成，耗时 {time.time() - start_time:.1f} 秒 ===")
    print(f"结果已保存至: {csv_filename}")
