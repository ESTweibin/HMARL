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
from concurrent.futures import ProcessPoolExecutor, as_completed
from psf_utils import PSF
from inform import Error
from shlib import Run

# ==================== 1. PVT 映射表与路径配置 ====================
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 1.6, 1: 1.8, 2: 2.0}
TEMP_MAP = {0: -40, 1: 27, 2: 125}

NETLIST_ORIG = "/home/wjfan/Yingbang_test/mymodel/vco/vco.scs"
PROCESS_DIR = "/home/wjfan/Yingbang_test/mymodel/vco/process"
ABS_MODEL = "/home/wjfan/Yingbang_test/mymodel/vco/T65ANALOG/models/spectre/toplevel.scs"

RUNS_DIR = os.path.join(PROCESS_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)
KEEP_RAW = False
KEEP_FAILED_RUNS = True

FIXED_VC = 0.9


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
    提取四个指标:
      1) phase_noise: pn('pnoise)
      2) output_swing: peakToPeak((v("/out3") - v("/out3n")) @ tran)
      3) power: abs(average(clip(i("/V0/PLUS") 2e-08 1e-06))) * 1.8
      4) frequency: frequency((v("/out3") - v("/out3n")) @ tran)
    """
    phase_noise_db, output_swing_vpp, power_mw, freq_hz = 0.0, 0.0, 0.0, 0.0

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

    # 4) frequency from tran: frequency((v(out3)-v(out3n)))
    try:
        tran_file = os.path.join(raw_dir, "tran.tran.tran")
        tran_data = PSF(tran_file)
        t = np.array(tran_data.get_sweep().abscissa, dtype=float)

        try:
            voutp = np.array(tran_data.get_signal("out3").ordinate, dtype=float)
        except Exception:
            voutp = np.array(tran_data.get_signal("/out3").ordinate, dtype=float)

        try:
            voutn = np.array(tran_data.get_signal("out3n").ordinate, dtype=float)
        except Exception:
            voutn = np.array(tran_data.get_signal("/out3n").ordinate, dtype=float)

        vdiff = voutp - voutn

        # 避开启动段，近似对齐 ADE 的 frequency() 行为
        t_start = max(2e-8, t.min())
        mask = t >= t_start
        t_use = t[mask]
        v_use = vdiff[mask]

        # 用中点阈值做上升沿检测（比“过零”更稳）
        vth = 0.5 * (float(np.max(v_use)) + float(np.min(v_use)))
        y = v_use - vth

        idx = np.where((y[:-1] <= 0) & (y[1:] > 0))[0]

        if len(idx) >= 2:
            tcross = []
            for i in idx:
                t1, t2 = t_use[i], t_use[i + 1]
                y1, y2 = y[i], y[i + 1]
                if y2 == y1:
                    continue
                tc = t1 - y1 * (t2 - t1) / (y2 - y1)
                tcross.append(tc)

            if len(tcross) >= 2:
                periods = np.diff(np.array(tcross, dtype=float))
                periods = periods[periods > 0]
                if periods.size > 0:
                    # 取后半段周期平均，减小启动段影响
                    half = periods.size // 2
                    use_periods = periods[half:] if periods.size >= 4 else periods
                    freq_hz = 1.0 / float(np.mean(use_periods))
    except Exception as e:
        print(f"  [Error] frequency 提取失败: {e}")

    return [phase_noise_db, output_swing_vpp, power_mw, freq_hz]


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

        # wlf_values 映射：新版本优化空间仅包含 13 组 [W, L, NF]
        # 兼容旧版本 40 维输入时，wlf_values[0] 仍可作为 vc 使用。
        if len(wlf_values) >= 40:
            param_map["vc"] = parse_value(wlf_values[0])
            base_offset = 1
        else:
            param_map["vc"] = parse_value(FIXED_VC)
            base_offset = 0

        for grp_idx in range(13):
            base = base_offset + grp_idx * 3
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
                line = re.sub(r'".*toplevel\.scs"', f'"{ABS_MODEL}"', line)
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
        return [0.0, 0.0, 0.0, 0.0]

    cmd = [
        "spectre",
        "+log", log_file,
        "-format", "psfascii",
        netlist_final,
        "-raw", raw_dir,
        "-64",
        "-va,forcecompile",
    ]

    success = False
    try:
        with open(log_file, "w") as log_f:
            subprocess.run(cmd, stdout=log_f, stderr=log_f, check=True)
        result = Calculate_vco_performance(raw_dir)
        success = True
    except subprocess.CalledProcessError:
        print(f"[Run Error] Spectre 失败 ({xyz}): 看日志 {log_file}")
        result = [0.0, 0.0, 0.0, 0.0]
    except Exception as e:
        print(f"[Python Error] ({xyz}): {e}")
        result = [0.0, 0.0, 0.0, 0.0]
    if not KEEP_RAW and (success or not KEEP_FAILED_RUNS):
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
        "Frequency(GHz)": round(res[3] / 1e9, 6),
    }


if __name__ == "__main__":

    # 兼容示例：旧版 40 维样本（[0] VC + 13 组 [W, L, NF]）
    wlf_raw = [
        # [0] VC
        '0.9',
        # [1-3] Grp 1 (MM13, INUHDV3, pch) -> w1, l1, f1
        '2u', '100n', '1',
        # [4-6] Grp 2 (MM12, INUHDV3, nch) -> w2, l2, f2
        '1.2u', '100n', '1',
        # [7-9] Grp 3 (NM4, Tune, nch) -> w3, l3, f3
        '5u', '100n', '8',
        # [10-12] Grp 4 (NM5, Tune, nch) -> w4, l4, f4
        '5u', '100n', '8',
        # [13-15] Grp 5 (NM6, Tune, nch) -> w5, l5, f5
        '5u', '100n', '8',
        # [16-18] Grp 6 (NM7, Tune, nch) -> w6, l6, f6
        '5u', '100n', '8',
        # [19-21] Grp 7 (PM3, Tune, pch) -> w7, l7, f7
        '8u', '100n', '15',
        # [22-24] Grp 8 (PM4, Tune, pch) -> w8, l8, f8
        '8u', '100n', '15',
        # [25-27] Grp 9 (PM5, Tune, pch) -> w9, l9, f9
        '8u', '100n', '15',
        # [28-30] Grp 10 (MM0, CLKNAND2UHDV2, pch) -> w10, l10, f10
        '1.2u', '100n', '1',
        # [31-33] Grp 11 (MM2, CLKNAND2UHDV2, pch) -> w11, l11, f11
        '1.2u', '100n', '1',
        # [34-36] Grp 12 (MM3, CLKNAND2UHDV2, nch) -> w12, l12, f12
        '600n', '100n', '1',
        # [37-39] Grp 13 (MM5, CLKNAND2UHDV2, nch) -> w13, l13, f13
        '600n', '100n', '1'
    ]


    xyz_list = [f"{x}{y}{z}" for x, y, z in itertools.product("01234", "012", "012")]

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
                    f"P={r['Power(uW)']}uW, F={r['Frequency(GHz)']}GHz"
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
