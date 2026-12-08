import os
import re
import shutil
import time
import uuid
import numpy as np
import pandas as pd
import itertools
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from psf_utils import PSF
from inform import Error
from shlib import Run

# ==================== 1. PVT 映射表与路径配置 ====================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 1.6, 1: 1.8, 2: 2.0}
TEMP_MAP = {0: -40, 1: 27}

NETLIST_ORIG = "/home/estweibin/pvtsizing/mymodel/vco/vco.scs"
PROCESS_DIR = "/home/estweibin/pvtsizing/mymodel/vco/process"
ABS_MODEL = "/home/estweibin/T65ANALOG/models/spectre/toplevel.scs"

RUNS_DIR = os.path.join(PROCESS_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)
KEEP_RAW = False

# 仿真失败占位（三指标）：与 Agent / tracker.FAIL_Y 一致。
# 在底层定义，避免从 Agent 反向导入造成循环依赖。
FAIL_Y = [0.0, 0.0, 1e6]


# ==================== 2. 工具函数区 ====================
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
                new_lines.append(f"parameters {new_param_str}\n")

            continue

        new_lines.append(line)

    if not params_found:
        new_param_str = " ".join([f"{k}={v}" for k, v in update_map.items()])
        new_lines.insert(0, f"parameters {new_param_str}\n")

    return new_lines


def _make_unique_tag(xyz: str) -> str:
    return f"{xyz}_pid{os.getpid()}_{int(time.time()*1e6)}_{uuid.uuid4().hex[:8]}"


# ==================== 3. 核心性能提取函数 ====================
def _safe_scalar(x):
    if hasattr(x, "__len__"):
        if len(x) == 0:
            return 0.0
        return float(np.array(x).flatten()[0])
    return float(x)


def Calculate_vco_performance(raw_dir):
    """
    提取三个指标:
      1) phase_noise: pn('pnoise)
      2) output_swing: peakToPeak((v("/out3") - v("/out3n")) @ tran)
      3) power: abs(average(clip(i("/V0/PLUS") 2e-08 1e-06))) * 1.8
    """
    phase_noise_db, output_swing_vpp, power_mw = 0.0, 0.0, 0.0

    # 1) phase noise from pnoise result @ 1MHz
    # 对齐 ADE: value(pn('pnoise) 1000000.0)
    try:
        pnoise_file = os.path.join(raw_dir, "pnoise.pm.pnoise")
        pnoise_data = PSF(pnoise_file)

        # 频率轴
        f = np.array(pnoise_data.get_sweep().abscissa, dtype=float)

        # 常见信号名尝试（优先 pm）
        pn_sig = None
        for name in ["pm", "PM", "pn", "out", "pnoise"]:
            try:
                pn_sig = np.array(pnoise_data.get_signal(name).ordinate)
                break
            except Exception:
                pass

        if pn_sig is None:
            # 兜底：取第一个可用信号
            try:
                all_names = pnoise_data.get_signal_names()
                if all_names:
                    pn_sig = np.array(pnoise_data.get_signal(all_names[0]).ordinate)
            except Exception:
                pn_sig = None

        if pn_sig is not None and f.size > 0 and pn_sig.size > 0:
            # 若为复数，取实部（ADE 标量表达式返回实值）
            if np.iscomplexobj(pn_sig):
                pn_sig = np.real(pn_sig)

            target_f = 1e6  # 1 MHz

            # 尽量使用插值，行为更接近 value(...)
            order = np.argsort(f)
            f_sorted = f[order]
            pn_sorted = pn_sig[order]

            if target_f <= f_sorted[0]:
                pn_at_1m = float(pn_sorted[0])
            elif target_f >= f_sorted[-1]:
                pn_at_1m = float(pn_sorted[-1])
            else:
                pn_at_1m = float(np.interp(target_f, f_sorted, pn_sorted))

            # 统一输出为 dBc/Hz。
            # 很多 PSF 里 pm 读出来是线性幅值（例如 1e-4），需要转成 dB：20*log10(x)
            # 如果已经是 dB（通常为负值），则直接使用。
            if pn_at_1m > 0:
                phase_noise_db = 20.0 * np.log10(max(pn_at_1m, 1e-300))
            else:
                phase_noise_db = pn_at_1m
    except Exception as e:
        print(f"  [Error] phase_noise 提取失败: {e}")

    # 2) output swing from tran
    try:
        tran_file = os.path.join(raw_dir, "tran.tran.tran")
        tran_data = PSF(tran_file)

        try:
            voutp = tran_data.get_signal("out3").ordinate
        except Exception:
            voutp = tran_data.get_signal("/out3").ordinate

        try:
            voutn = tran_data.get_signal("out3n").ordinate
        except Exception:
            voutn = tran_data.get_signal("/out3n").ordinate

        vdiff = np.array(voutp) - np.array(voutn)
        output_swing_vpp = float(np.max(vdiff) - np.min(vdiff))
    except Exception as e:
        print(f"  [Error] output_swing 提取失败: {e}")

    # 3) power from tran, clip current window [20ns, 1us], then avg abs * 1.8
    try:
        tran_file = os.path.join(raw_dir, "tran.tran.tran")
        tran_data = PSF(tran_file)
        t = np.array(tran_data.get_sweep().abscissa)

        i_sig = None
        for name in ["V0:p", "v0:p", "/V0/PLUS", "I(V0)"]:
            try:
                i_sig = np.array(tran_data.get_signal(name).ordinate)
                break
            except Exception:
                pass

        if i_sig is None:
            raise RuntimeError("未找到电源电流信号 (V0:p)")

        mask = (t >= 2e-8) & (t <= 1e-6)
        if np.any(mask):
            i_clip = i_sig[mask]
        else:
            i_clip = i_sig

        power_mw = abs(float(np.mean(i_clip))) * 1.8 * 1e3
    except Exception as e:
        print(f"  [Error] power 提取失败: {e}")

    return [phase_noise_db, output_swing_vpp, power_mw]


# ==================== 4. 主仿真流程函数 ====================
def pvtf_vco_circuit(xyz, wlf_values):
    x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])

    corner_name = CORNER_MAP.get(x, "tt_lib")
    vdd_val = VDD_MAP.get(y, 1.8)
    temp_val = TEMP_MAP.get(z, 27)

    tag = _make_unique_tag(xyz)
    work_dir = os.path.join(RUNS_DIR, f"job_{tag}")
    raw_dir = os.path.join(work_dir, "raw")

    os.makedirs(raw_dir, exist_ok=True)

    netlist_final = os.path.join(work_dir, "input.scs")
    log_file = os.path.join(work_dir, "spectre.out")

    param_map = {}
    if len(wlf_values) > 0:
        # 与 gainboosting 逻辑一致: VDD 用 XYZ 映射而不是优化变量
        param_map["vdd"] = vdd_val

        # wlf_values 映射（按当前 wlf_raw 分组顺序）
        # [0-38] (13 groups * [W, L, NF])
        for grp_idx in range(13):
            base = grp_idx * 3
            w_val = wlf_values[base]
            l_val = wlf_values[base + 1]
            f_val = wlf_values[base + 2]

            net_id = grp_idx + 1  # Grp1->w1/l1/f1 ... Grp13->w13/l13/f13
            param_map[f"w{net_id}"] = parse_value(w_val)
            param_map[f"l{net_id}"] = parse_value(l_val)
            try:
                param_map[f"f{net_id}"] = str(int(float(str(f_val))))
            except Exception:
                param_map[f"f{net_id}"] = str(f_val)
    else:
        param_map["vdd"] = parse_value(vdd_val)

    try:
        with open(NETLIST_ORIG, "r") as f:
            lines = f.readlines()

        lines = replace_parameters_block(lines, param_map)

        final_lines = []
        for line in lines:
            if "toplevel.scs" in line:
                line = re.sub(r'".*toplevel\\.scs"', f'"{ABS_MODEL}"', line)
                line = re.sub(r"section=[a-zA-Z0-9_]+", f"section={corner_name}", line)

            if "simulatorOptions" in line:
                line = re.sub(r"temp=[^ \t\n]+", f"temp={temp_val}", line)
                line = re.sub(r"tnom=[^ \t\n]+", f"tnom={temp_val}", line)

            # 保证供电电压随PVT变化
            if re.search(r"^\s*V0\s*\(", line):
                line = re.sub(r"dc=[^ \t\n]+", f"dc={vdd_val}", line)

            final_lines.append(line)

        with open(netlist_final, "w") as f:
            f.writelines(final_lines)

    except Exception as e:
        print(f"[Error] 网表处理错误: {e}")
        return list(FAIL_Y)

    cmd = [
        "spectre",
        "+log", log_file,
        "-format", "psfascii",
        netlist_final,
        "-raw", raw_dir,
        "-64",
        "-va,forcecompile",
    ]

    # 底层 Spectre 启动统计（与评估尝试数分离；ProcessPool 子进程内仅更新本进程 tracker）
    try:
        from simulation_tracker import get_tracker
        get_tracker().note_spectre_launch(is_retry=False)
    except Exception:
        pass

    try:
        Run(cmd, "soEW0")
        result = Calculate_vco_performance(raw_dir)
    except Error:
        print(f"[Run Error] Spectre 失败 ({xyz}): 看日志 {log_file}")
        result = list(FAIL_Y)
    except Exception as e:
        print(f"[Python Error] ({xyz}): {e}")
        result = list(FAIL_Y)

    if not KEEP_RAW:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

    return result


# ==================== 5. 并行测试入口 ====================
def run_one_xyz_task(xyz_str):
    current_wlf = wlf_raw
    res = pvtf_vco_circuit(xyz_str, current_wlf)

    return {
        "XYZ": xyz_str,
        "Corner": CORNER_MAP.get(int(xyz_str[0])),
        "VDD(V)": VDD_MAP.get(int(xyz_str[1])),
        "Temp(C)": TEMP_MAP.get(int(xyz_str[2])),
        "PhaseNoise(dBc/Hz)": round(res[0], 4),
        "OutputSwing(Vpp)": round(res[1], 6),
        "Power(mW)": round(res[2], 6),
    }


if __name__ == "__main__":

    wlf_raw = [
        # Grp1  INUHDV3 pch
        '2.8u', '220n', '1',
        # Grp2  INUHDV3 nch
        '2.0u', '220n', '1',
        # Grp3  Tune nch
        '6.5u', '240n', '10',
        # Grp4  Tune nch
        '6.5u', '240n', '10',
        # Grp5  Tune nch
        '6.5u', '240n', '10',
        # Grp6  Tune nch
        '6.5u', '240n', '10',
        # Grp7  Tune pch
        '9.2u', '240n', '16',
        # Grp8  Tune pch
        '9.2u', '240n', '16',
        # Grp9  Tune pch
        '9.2u', '240n', '16',
        # Grp10 NAND pch
        '1.8u', '220n', '1',
        # Grp11 NAND pch
        '1.8u', '220n', '1',
        # Grp12 NAND nch
        '700n', '220n', '1',
        # Grp13 NAND nch
        '700n', '220n', '1'
    ]


    xyz_list = [f"{x}{y}{z}" for x, y, z in itertools.product("01234", "012", "01")]

    print(f"=== 开始并行仿真 {len(xyz_list)} 个 Corner ===")
    start_time = time.time()

    results_data = []

    with ProcessPoolExecutor(max_workers=1) as executor:
        future_dict = {executor.submit(run_one_xyz_task, xyz): xyz for xyz in xyz_list}

        for future in as_completed(future_dict):
            xyz = future_dict[future]
            try:
                r = future.result()
                results_data.append(r)
                print(
                    f"[{xyz}] PN={r['PhaseNoise(dBc/Hz)']}, "
                    f"Swing={r['OutputSwing(Vpp)']}Vpp, "
                    f"P={r['Power(mW)']}mW"
                )
            except Exception as e:
                print(f"[{xyz}] 任务异常: {e}")

    timestamp = datetime.now().strftime("%m%d_%H%M")
    csv_filename = f"VCO_PVT_{timestamp}.csv"

    df = pd.DataFrame(results_data)
    df = df.sort_values(by="XYZ")
    df.to_csv(csv_filename, index=False)

    duration = time.time() - start_time
    print(f"\n=== 全部完成，耗时 {duration:.1f} 秒 ===")
    print(f"结果已保存至: {csv_filename}")
