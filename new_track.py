#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KEK 纵向宏粒子追踪（CuPy 加速版）

特点
------
1) 使用 CuPy 在 GPU 上进行：
   - CIC 沉积/插值
   - FFT 卷积（长程尾场核）
   - 粒子推进与统计
2) 从阻抗（Hz, Ohm）反变换得到 wake W(tau) [V/C]，并支持因果截断与整体符号翻转
3) 使用“电压踢”模型（推荐与阻抗单位一致）：
   V_ind = Q_bunch * ∫ λ(q') W(q-q') dq'
   Δp = -(V_ind/E0)/σδ0，并在每圈 steps_per_turn 均分

依赖
------
需要你的机器上有 NVIDIA GPU + CUDA，并安装 CuPy，例如：
  pip install cupy-cuda12x --break-system-packages
或根据你的 CUDA 版本选择 cupy-cuda11x/cuda12x。

用法示例
--------
将参数写入 JSON 配置文件（默认与脚本同名的 new_track.json），然后直接运行：
  python3 new_track.py

也可用环境变量指定配置文件路径：
  SPTRACK_CONFIG=/path/to/your_config.json python3 new_track.py

输出
----
每个电流点一个子目录：
  out_dir/RING_IbXmA/  内含：
    - *_sigma_vs_turn.csv
    - *_sigma_vs_turn.png
并额外输出 scan_summary.csv / scan_summary.png（末段均值±RMS）
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
plt.style.use("default")
plt.rcParams.update(
    {
        "font.size": 20,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.linewidth": 1.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": False,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
    }
)
try:
    import cupy as cp
except Exception as e:  # pragma: no cover
    raise SystemExit(
        "本脚本需要 CuPy（GPU/CUDA）。请在你的 GPU 机器上安装 cupy 后再运行。\n"
        f"导入失败原因：{e}"
    )


C_LIGHT = 299_792_458.0


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def read_impedance_txt(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    读阻抗文件（Hz, Ohm）
    支持格式：
      - 3列：f, Re(Z), Im(Z)
      - 4列：f, x, Re(Z), Im(Z)
    返回：
      freq_Hz, Z_complex(Ohm)
    """
    data = np.loadtxt(path)
    freq = data[:, 0].astype(float)
    if data.shape[1] >= 4:
        re_z = data[:, 2]
        im_z = data[:, 3]
    elif data.shape[1] == 3:
        re_z = data[:, 1]
        im_z = data[:, 2]
    else:
        raise ValueError(f"阻抗文件列数不足（需要3或4列），实际为 {data.shape[1]} 列")
    Z = re_z.astype(float) + 1j * im_z.astype(float)
    return freq, Z


def apply_highfreq_hann_taper(Z: np.ndarray, frac: float) -> np.ndarray:
    """
    对最高频端做 Hann 滚降（从1平滑降到0），用于抑制硬截断导致的时域振铃。

    参数
    ----
    frac : float
        滚降段占总点数比例，例如 0.05 表示最后5%的频点做 Hann 窗。
    """
    if frac <= 0:
        return Z
    n = len(Z)
    m = max(1, int(round(n * float(frac))))
    if m >= n:
        m = n - 1
    # s=0..1，w从1->0：w = 0.5*(1+cos(pi*s))
    s = np.linspace(0.0, 1.0, m, endpoint=True)
    w = 0.5 * (1.0 + np.cos(np.pi * s))
    Z2 = Z.copy()
    Z2[-m:] *= w
    return Z2


def impedance_to_wake(freq_Hz: np.ndarray, Z: np.ndarray, nout: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    用与 wp_generate.py 一致的方式将阻抗反变换到 wake：
      wake_raw = irfft(Z, n=nout) * nout * df
      tau = fftshift(fftfreq(nout, df))
    注：若 nout 未指定，默认 nout=len(Z)，行为与原 wp_generate 一致（会裁剪到 nout//2+1）。
    """
    mask = ~np.isnan(Z)
    Z = Z[mask]
    freq = freq_Hz[mask]
    if len(freq) < 6:
        raise ValueError("阻抗数据点数太少，无法计算 df")
    df = float(freq[5] - freq[4])
    nout = int(nout or len(Z))

    tau = np.fft.fftshift(np.fft.fftfreq(nout, df))
    wake_raw = np.fft.irfft(np.array(Z), n=nout, axis=0) * nout * df
    wake = np.fft.fftshift(wake_raw)
    return tau.astype(float), np.real(wake).astype(float)


def pseudo_wake_potential(
    tau: np.ndarray,
    wake_tau: np.ndarray,
    sigma_t: float,
    drive_factor: float = 25.0,
    start_sigma: float = -4.0,
    end_sigma: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    用窄高斯驱动束团对 wake 做卷积，得到“伪 wake potential”（起到平滑/低通的效果）。

    参考你仓库中 wp_generate.get_truncated_wake_potential_fixed_size 的思路：
      wake_potential(t) = (λ_drive * (-wake))(t) * dt
    其中 λ_drive 使用 sigma/drive_factor 的窄高斯。

    返回：
      t, wake_potential(t)  （t 为新的时间轴，长度与 wake_tau 相同）
    """
    if len(tau) < 2:
        raise ValueError("tau 数组太短，无法构造伪 wake potential")
    dt = float(tau[1] - tau[0])

    t = np.asarray(tau, dtype=float)
    drive_sigma = float(sigma_t) / float(drive_factor)
    bunch = np.exp(-0.5 * (t / drive_sigma) ** 2) / (drive_sigma * np.sqrt(2.0 * np.pi))
    bunch /= np.trapz(bunch, t)

    wake_p_full = np.convolve(bunch, -wake_tau, mode="same") * dt
    wake_p = np.zeros_like(wake_p_full, dtype=float)
    lo = float(start_sigma) * float(sigma_t)
    hi = float(end_sigma) * float(sigma_t)
    m = (t >= lo) & (t <= hi)
    wake_p[m] = wake_p_full[m]
    return t.astype(float), wake_p.astype(float)


def build_centered_kernel_from_wake(
    q_min: float,
    q_max: float,
    n_grid: int,
    tau: np.ndarray,
    wake_tau: np.ndarray,
    sigma_z0_m: float,
    noncausal: bool,
    wake_sign: float,
) -> Tuple[np.ndarray, float]:
    """
    构造 centered kernel k_centered（长度 2n-1），其索引对应 diffs=(q_test-q_src)。
    映射关系：tau = (z_test - z_src)/c = (q_test-q_src)*sigma_t0
    """
    dq = (q_max - q_min) / (n_grid - 1)
    idx = np.arange(-(n_grid - 1), n_grid, dtype=float)
    diffs = idx * dq

    sigma_t0 = sigma_z0_m / C_LIGHT
    tau_q = diffs * sigma_t0
    k = np.interp(tau_q, tau, wake_tau, left=0.0, right=0.0)
    if not noncausal:
        k = np.where(diffs >= 0.0, k, 0.0)
    return (wake_sign * k).astype(float), float(dq)


def deposit_cic(q: cp.ndarray, q_min: float, dq: float, n_grid: int) -> cp.ndarray:
    """
    CIC 沉积（GPU）：返回未归一化的 λ(q)（后续需除以 sum* dq）。
    用 cp.bincount 实现，比 cp.add.at 通常更快。
    """
    x = (q - q_min) / dq
    i0 = cp.floor(x).astype(cp.int32)
    w1 = x - i0
    w0 = 1.0 - w1
    mask = (i0 >= 0) & (i0 < n_grid - 1)
    i0m = i0[mask]
    w0m = w0[mask]
    w1m = w1[mask]
    lam0 = cp.bincount(i0m, weights=w0m, minlength=n_grid)
    lam1 = cp.bincount(i0m + 1, weights=w1m, minlength=n_grid)
    return lam0 + lam1


def interp_cic(q: cp.ndarray, grid_val: cp.ndarray, q_min: float, dq: float) -> cp.ndarray:
    """
    CIC 插值（GPU）：超出网格范围的粒子取 0。
    """
    n_grid = int(grid_val.size)
    x = (q - q_min) / dq
    i0 = cp.floor(x).astype(cp.int32)
    w1 = x - i0
    w0 = 1.0 - w1
    out = cp.zeros_like(q, dtype=cp.float64)
    mask = (i0 >= 0) & (i0 < n_grid - 1)
    i0m = i0[mask]
    out[mask] = w0[mask] * grid_val[i0m] + w1[mask] * grid_val[i0m + 1]
    return out


class PICConvolver:
    """
    线性卷积（same）：
      K(q) = ∫ λ(q') * W(q-q') dq'
    其中 W_centered 为 centered kernel（长度 2n-1），已经在 diffs 网格上采样。
    """

    def __init__(self, k_centered: cp.ndarray, dq: float):
        self.k_centered = k_centered.astype(cp.float64)
        self.dq = float(dq)
        self.n = int((k_centered.size + 1) // 2)
        self.n_full = self.n + (2 * self.n - 1) - 1  # 3n-2
        self.nfft = _next_pow2(self.n_full)
        self.fk = cp.fft.rfft(self.k_centered, self.nfft)

    def convolve_same(self, lam: cp.ndarray) -> cp.ndarray:
        fa = cp.fft.rfft(lam, self.nfft)
        full = cp.fft.irfft(fa * self.fk, self.nfft)[: self.n_full] * self.dq
        start = self.n - 1
        return full[start : start + self.n]


@dataclass
class RingParams:
    # 你给定的物理参数
    energy_eV: float = 1.4e9
    circum_m: float = 172.8
    h: int = 200
    tau_d_s: float = 0.69e-3
    sigma_z0_m: float = 2.87e-3
    sigma_delta0: float = 1.23e-3

    # 由 RF 推导的小振幅同步调谐 νs（你也可以手动覆盖）
    nu_s: float = 0.08498442669236429

    # 数值参数（保持不变）
    turns: int = 10000
    steps_per_turn: int = 1
    grid_points: int = 1024
    q_min: float = -10.0
    q_max: float = 10.0
    seed: int = 1


@dataclass
class DiagnosticsParams:
    tail_turns: int = 2000
    phase_space: bool = True
    phase_space_samples: int = 20000
    phase_space_snapshots: int = 5
    hist_bins: int = 120


def run_one_current(
    rp: RingParams,
    convolver: PICConvolver,
    dq: float,
    Ib_mA: float,
    out_dir: str,
    macro_particles: int,
    record_step: int,
    diffusion: str,
    kick_mode: str,
    diag: DiagnosticsParams,
) -> Tuple[str, str]:
    """
    跑一个单束电流点，输出 sigma_vs_turn.csv/png
    """
    os.makedirs(out_dir, exist_ok=True)
    rs = np.random.default_rng(rp.seed)
    cp.random.seed(int(rp.seed))

    # 粒子初始化：q,p 都用 N(0,1)（归一化坐标）
    q = cp.asarray(rs.normal(0.0, 1.0, size=macro_particles), dtype=cp.float64)
    p = cp.asarray(rs.normal(0.0, 1.0, size=macro_particles), dtype=cp.float64)

    # 每圈步长（线性旋转）
    dtheta = 2.0 * math.pi * float(rp.nu_s) / float(rp.steps_per_turn)
    cth = math.cos(dtheta)
    sth = math.sin(dtheta)

    # 阻尼/扩散
    T0 = float(rp.circum_m / C_LIGHT)
    dt_step = T0 / float(rp.steps_per_turn)
    a_damp = math.exp(-dt_step / float(rp.tau_d_s))
    noise_coeff_p = math.sqrt(max(0.0, (1.0 - a_damp * a_damp))) if diffusion == "ou" else 0.0

    # 束电荷（C）
    f0 = C_LIGHT / float(rp.circum_m)
    Qb = (float(Ib_mA) * 1e-3) / f0

    record_step = max(1, int(record_step))
    n_rec = rp.turns // record_step + (1 if (rp.turns % record_step) else 0)
    turns_rec = np.zeros(n_rec, dtype=int)
    sigma_z = np.zeros(n_rec, dtype=float)
    sigma_delta = np.zeros(n_rec, dtype=float)
    rec_i = 0

    tail_turns = int(max(1, min(int(diag.tail_turns), int(rp.turns))))
    tail_start_turn = int(rp.turns - tail_turns + 1)
    snapshots = int(max(1, diag.phase_space_snapshots))
    sample_n = int(max(1, min(int(diag.phase_space_samples), int(macro_particles))))
    hist_bins = int(max(20, diag.hist_bins))
    snap_turns = {int(rp.turns)}
    if snapshots >= 2:
        for i in range(snapshots):
            tt = int(round(tail_start_turn + i * (tail_turns - 1) / (snapshots - 1)))
            tt = max(1, min(int(rp.turns), tt))
            snap_turns.add(tt)

    q_samples = []
    p_samples = []

    for t in range(rp.turns):
        if kick_mode == "lumped":
            lam = deposit_cic(q, rp.q_min, dq, rp.grid_points)
            lam = lam / (cp.sum(lam) * dq)
            K_grid = convolver.convolve_same(lam)
            k_part = interp_cic(q, K_grid, rp.q_min, dq)
            V_ind = Qb * k_part
            dp = (-(V_ind / float(rp.energy_eV)) / float(rp.sigma_delta0))
            p = p + dp

        for _ in range(rp.steps_per_turn):
            if kick_mode == "distributed":
                lam = deposit_cic(q, rp.q_min, dq, rp.grid_points)
                lam = lam / (cp.sum(lam) * dq)
                K_grid = convolver.convolve_same(lam)
                k_part = interp_cic(q, K_grid, rp.q_min, dq)
                V_ind = Qb * k_part
                dp = (-(V_ind / float(rp.energy_eV)) / float(rp.sigma_delta0)) / float(rp.steps_per_turn)
                p = p + dp

            # 线性旋转
            q_new = cth * q + sth * p
            p_new = -sth * q + cth * p
            q, p = q_new, p_new

            # 6) 阻尼/扩散：ou=带量子激发；none=仅阻尼（曲线会更“干净”，但不保持平衡能散）
            if diffusion == "ou":
                p = a_damp * p + noise_coeff_p * cp.random.normal(0.0, 1.0, size=p.size, dtype=cp.float64)
            else:
                p = a_damp * p

        if bool(diag.phase_space) and ((t + 1) >= tail_start_turn) and ((t + 1) in snap_turns):
            idx = cp.random.randint(0, int(macro_particles), size=sample_n, dtype=cp.int32)
            q_samples.append(cp.asnumpy(q[idx]))
            p_samples.append(cp.asnumpy(p[idx]))

        if ((t + 1) % record_step == 0) or ((t + 1) == rp.turns):
            turns_rec[rec_i] = t + 1
            sigma_z[rec_i] = float(cp.std(q).get()) * float(rp.sigma_z0_m)
            sigma_delta[rec_i] = float(cp.std(p).get()) * float(rp.sigma_delta0)
            rec_i += 1

    csv_path = os.path.join(out_dir, "sigma_vs_turn.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("turn,sigma_z_m,sigma_z_mm,sigma_delta,sigma_delta_1e3\n")
        for i in range(rec_i):
            f.write(
                f"{turns_rec[i]},{sigma_z[i]:.8e},{sigma_z[i]*1e3:.6f},{sigma_delta[i]:.8e},{sigma_delta[i]*1e3:.6f}\n"
            )

    png_path = os.path.join(out_dir, "sigma_vs_turn.png")
    try:
        plt = _import_pyplot()

        fig, ax = plt.subplots(1, 2, figsize=[12.8,4.8], sharex=True)
        ax[0].plot(turns_rec[:rec_i], sigma_z[:rec_i] * 1e3, lw=1.0)
        ax[0].set_ylabel(r"$\sigma_z$ (mm)")
        ax[0].grid(True, alpha=0.3)

        ax[1].plot(turns_rec[:rec_i], sigma_delta[:rec_i] * 1e3, lw=1.0)
        ax[1].set_ylabel(r"$\sigma_\delta$ ($\times 10^{-3}$)")
        ax[1].set_xlabel("turn")
        ax[1].grid(True, alpha=0.3)
        fig.savefig(png_path, bbox_inches="tight", dpi=900)
        plt.close(fig)
    except Exception:
        png_path = ""

    if bool(diag.phase_space) and q_samples:
        try:
            plt = _import_pyplot()

            q_all = np.concatenate(q_samples, axis=0).astype(float)
            p_all = np.concatenate(p_samples, axis=0).astype(float)

            def moments(x: np.ndarray) -> tuple[float, float, float, float]:
                mu = float(np.mean(x))
                c = x - mu
                m2 = float(np.mean(c * c))
                if m2 <= 0.0:
                    return mu, 0.0, float("nan"), float("nan")
                m3 = float(np.mean(c * c * c))
                m4 = float(np.mean((c * c) * (c * c)))
                s = math.sqrt(m2)
                skew = m3 / (s * s * s)
                kurt_excess = m4 / (m2 * m2) - 3.0
                return mu, s, float(skew), float(kurt_excess)

            q_mu, q_std, q_skew, q_kurt = moments(q_all)
            p_mu, p_std, p_skew, p_kurt = moments(p_all)

            stats_csv = os.path.join(out_dir, f"phase_space_tail_stats_last{tail_turns}.csv")
            with open(stats_csv, "w", encoding="utf-8") as f:
                f.write("var,mean,std,skew,excess_kurtosis,n\n")
                f.write(f"q,{q_mu:.10e},{q_std:.10e},{q_skew:.10e},{q_kurt:.10e},{q_all.size}\n")
                f.write(f"p,{p_mu:.10e},{p_std:.10e},{p_skew:.10e},{p_kurt:.10e},{p_all.size}\n")

            z_mm = q_all * float(rp.sigma_z0_m) * 1e3
            d_1e3 = p_all * float(rp.sigma_delta0) * 1e3
            fig, ax = plt.subplots(1, 1)
            h2d, xedges, yedges = np.histogram2d(z_mm, d_1e3, bins=int(max(50, hist_bins)))
            img = ax.imshow(
                h2d.T,
                origin="lower",
                aspect="auto",
                extent=[float(xedges[0]), float(xedges[-1]), float(yedges[0]), float(yedges[-1])],
                cmap="viridis_r",
            )
            fig.colorbar(img, ax=ax, pad=0.02, label="counts")
            ax.set_xlabel(r"$z$ (mm)")
            ax.set_ylabel(r"$\delta$ ($\times 10^{-3}$)")
            ax.grid(True, alpha=0.2)

            fig.savefig(os.path.join(out_dir, f"phase_space_last{tail_turns}.png"), bbox_inches="tight", dpi=900)
            plt.close(fig)

            xs = np.linspace(-6.0, 6.0, 1200)
            gq = np.exp(-0.5 * ((xs - q_mu) / max(q_std, 1e-18)) ** 2) / (max(q_std, 1e-18) * np.sqrt(2.0 * np.pi))
            gp = np.exp(-0.5 * ((xs - p_mu) / max(p_std, 1e-18)) ** 2) / (max(p_std, 1e-18) * np.sqrt(2.0 * np.pi))

            fig, ax = plt.subplots(1, 2, figsize=[12.8,4.8], sharex=True)
            ax[0].hist(q_all, bins=hist_bins, density=True, alpha=0.7)
            ax[0].plot(xs, gq, lw=1.5)
            ax[0].set_ylabel("pdf")
            ax[0].grid(True, alpha=0.2)

            ax[1].hist(p_all, bins=hist_bins, density=True, alpha=0.7)
            ax[1].plot(xs, gp, lw=1.5)
            ax[1].set_xlabel("normalized coordinate")
            ax[1].set_ylabel("pdf")
            ax[1].grid(True, alpha=0.2)
            fig.savefig(os.path.join(out_dir, f"gaussian_compare_last{tail_turns}.png"), bbox_inches="tight", dpi=900)
            plt.close(fig)

            bins = np.linspace(float(np.min(z_mm)), float(np.max(z_mm)), hist_bins + 1)
            hist, edges = np.histogram(z_mm, bins=bins, density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            z_mu = float(np.mean(z_mm))
            z_std = float(np.std(z_mm))
            z_std_safe = max(z_std, 1e-18)
            g = np.exp(-0.5 * ((centers - z_mu) / z_std_safe) ** 2) / (z_std_safe * np.sqrt(2.0 * np.pi))

            prof_csv = os.path.join(out_dir, f"current_profile_last{tail_turns}.csv")
            with open(prof_csv, "w", encoding="utf-8") as f:
                f.write("z_mm,pdf_per_mm,gaussian_fit_per_mm\n")
                for x, y, yg in zip(centers, hist, g):
                    f.write(f"{x:.10g},{y:.10e},{yg:.10e}\n")

            fig, ax = plt.subplots(1, 1)
            ax.plot(centers, hist, lw=1.2, label="data (tail)")
            ax.plot(centers, g, lw=1.4, label="gaussian fit")
            ax.set_xlabel("z (mm)")
            ax.set_ylabel("pdf (1/mm)")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.savefig(os.path.join(out_dir, f"current_profile_last{tail_turns}.png"), bbox_inches="tight", dpi=900)
            plt.close(fig)
        except Exception as e:
            try:
                import traceback

                err_path = os.path.join(out_dir, f"diagnostics_last{tail_turns}_error.txt")
                with open(err_path, "w", encoding="utf-8") as f:
                    f.write(str(e) + "\n")
                    f.write(traceback.format_exc())
            except Exception:
                pass

    return csv_path, png_path


def main() -> None:
    if len(sys.argv) != 1:
        raise SystemExit("本脚本不再接受命令行参数。请通过 JSON 配置文件传参（默认 new_track.json；或设置环境变量 SPTRACK_CONFIG 指定路径）。")

    cfg_path = os.environ.get("SPTRACK_CONFIG", str(Path(__file__).with_suffix(".json")))
    cfg_file = Path(cfg_path).expanduser()
    if not cfg_file.is_file():
        raise SystemExit(f"找不到配置文件：{cfg_file}\n请在脚本同目录放置 new_track.json，或设置环境变量 SPTRACK_CONFIG=你的配置文件路径。")
    with cfg_file.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise SystemExit("配置文件顶层必须是 JSON object")

    base_dir = cfg_file.resolve().parent

    def get_section(name: str) -> dict:
        sec = cfg.get(name, {})
        if sec is None:
            return {}
        if not isinstance(sec, dict):
            raise SystemExit(f"配置项 {name} 必须是 object")
        return sec

    def as_path(value: str) -> str:
        p = Path(str(value)).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        return str(p)

    def as_float(v: object) -> float:
        if isinstance(v, (int, float)):
            return float(v)
        raise SystemExit(f"需要数值，得到：{v!r}")

    def as_int(v: object) -> int:
        if isinstance(v, bool):
            raise SystemExit(f"需要整数，得到：{v!r}")
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, float) and float(v).is_integer():
            return int(v)
        raise SystemExit(f"需要整数，得到：{v!r}")

    def as_bool(v: object) -> bool:
        if isinstance(v, bool):
            return bool(v)
        raise SystemExit(f"需要布尔值 true/false，得到：{v!r}")

    impedance = cfg.get("impedance", None)
    if not isinstance(impedance, str) or not impedance.strip():
        raise SystemExit("配置中必须提供 impedance（阻抗文件路径）")
    impedance_path = as_path(impedance)

    out_root_cfg = cfg.get("out", "")
    if out_root_cfg is None:
        out_root_cfg = ""
    if not isinstance(out_root_cfg, str):
        raise SystemExit("配置 out 必须是字符串")

    ring_cfg = get_section("ring")
    rp = RingParams()
    for k, v in ring_cfg.items():
        if not hasattr(rp, k):
            raise SystemExit(f"ring 中不支持的字段：{k}")
        cur = getattr(rp, k)
        if isinstance(cur, int):
            setattr(rp, k, as_int(v))
        else:
            setattr(rp, k, as_float(v))

    num_cfg = get_section("numerics")
    macro_particles = as_int(num_cfg.get("macro_particles", 3000))
    record_step = as_int(num_cfg.get("record_step", 1))
    diffusion = str(num_cfg.get("diffusion", "ou"))
    if diffusion not in {"ou", "none"}:
        raise SystemExit("numerics.diffusion 只能是 'ou' 或 'none'")

    wake_cfg = get_section("wake")
    noncausal_wake = as_bool(wake_cfg.get("noncausal_wake", False))
    wake_sign = as_float(wake_cfg.get("wake_sign", 1.0))
    ifft_nout = as_int(wake_cfg.get("ifft_nout", 0))

    freq_taper = str(wake_cfg.get("freq_taper", "none"))
    if freq_taper not in {"none", "hann"}:
        raise SystemExit("wake.freq_taper 只能是 'none' 或 'hann'")
    taper_frac = as_float(wake_cfg.get("taper_frac", 0.05))

    wake_kernel = str(wake_cfg.get("wake_kernel", "wake"))
    if wake_kernel not in {"wake", "wake_potential"}:
        raise SystemExit("wake.wake_kernel 只能是 'wake' 或 'wake_potential'")
    drive_factor = as_float(wake_cfg.get("drive_factor", 25.0))
    start_sigma = as_float(wake_cfg.get("start_sigma", -2.0))
    end_sigma = as_float(wake_cfg.get("end_sigma", 10.0))
    dump_wake = as_bool(wake_cfg.get("dump_wake", False))
    wake_plot_range_sigma = as_float(wake_cfg.get("wake_plot_range_sigma", 20.0))
    kick_mode = str(wake_cfg.get("kick_mode", "lumped"))
    if kick_mode not in {"lumped", "distributed"}:
        raise SystemExit("wake.kick_mode 只能是 'lumped' 或 'distributed'")

    cur_cfg = get_section("current")
    ItotalA = cur_cfg.get("ItotalA", None)
    IminA = cur_cfg.get("IminA", None)
    ImaxA = cur_cfg.get("ImaxA", None)
    nI = as_int(cur_cfg.get("nI", 12))

    summary_cfg = get_section("summary")
    window_fraction = as_float(summary_cfg.get("window_fraction", 0.2))

    diag_cfg = get_section("diagnostics")
    diag = DiagnosticsParams(
        tail_turns=as_int(diag_cfg.get("tail_turns", 2000)),
        phase_space=as_bool(diag_cfg.get("phase_space", True)),
        phase_space_samples=as_int(diag_cfg.get("phase_space_samples", 20000)),
        phase_space_snapshots=as_int(diag_cfg.get("phase_space_snapshots", 5)),
        hist_bins=as_int(diag_cfg.get("hist_bins", 120)),
    )

    if not Path(impedance_path).is_file():
        raise SystemExit(f"阻抗文件不存在：{impedance_path}")
    if rp.h <= 0:
        raise SystemExit("ring.h 必须为正整数")
    if rp.circum_m <= 0:
        raise SystemExit("ring.circum_m 必须为正数")
    if rp.energy_eV <= 0:
        raise SystemExit("ring.energy_eV 必须为正数")
    if rp.tau_d_s <= 0:
        raise SystemExit("ring.tau_d_s 必须为正数")
    if rp.sigma_z0_m <= 0:
        raise SystemExit("ring.sigma_z0_m 必须为正数")
    if rp.sigma_delta0 <= 0:
        raise SystemExit("ring.sigma_delta0 必须为正数")
    if rp.turns <= 0:
        raise SystemExit("ring.turns 必须为正整数")
    if rp.steps_per_turn <= 0:
        raise SystemExit("ring.steps_per_turn 必须为正整数")
    if rp.grid_points < 16:
        raise SystemExit("ring.grid_points 过小（建议 >=16）")
    if not (rp.q_max > rp.q_min):
        raise SystemExit("ring.q_max 必须大于 ring.q_min")
    if macro_particles <= 0:
        raise SystemExit("numerics.macro_particles 必须为正整数")
    if record_step <= 0:
        raise SystemExit("numerics.record_step 必须为正整数")
    if not (0.0 < window_fraction <= 1.0):
        raise SystemExit("summary.window_fraction 必须在 (0, 1] 内")
    if not (0.0 <= taper_frac <= 1.0):
        raise SystemExit("wake.taper_frac 必须在 [0, 1] 内")
    if ifft_nout < 0:
        raise SystemExit("wake.ifft_nout 必须为非负整数")
    if drive_factor <= 0:
        raise SystemExit("wake.drive_factor 必须为正数")
    if not (end_sigma > start_sigma):
        raise SystemExit("wake.end_sigma 必须大于 wake.start_sigma")
    if diag.tail_turns <= 0:
        raise SystemExit("diagnostics.tail_turns 必须为正整数")
    if diag.phase_space_samples <= 0:
        raise SystemExit("diagnostics.phase_space_samples 必须为正整数")
    if diag.phase_space_snapshots <= 0:
        raise SystemExit("diagnostics.phase_space_snapshots 必须为正整数")
    if diag.hist_bins < 20:
        raise SystemExit("diagnostics.hist_bins 过小（建议 >=20）")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_root = (as_path(out_root_cfg) if out_root_cfg.strip() else str((base_dir / f"out_cupy_{stamp}").resolve()))
    os.makedirs(out_root, exist_ok=True)
    try:
        T0 = float(rp.circum_m) / C_LIGHT
        dt_step = T0 / float(rp.steps_per_turn)
        a_step = math.exp(-dt_step / float(rp.tau_d_s))
        a_turn = math.exp(-T0 / float(rp.tau_d_s))
        used = {
            "config_path": str(cfg_file.resolve()),
            "ring": asdict(rp),
            "numerics": {"macro_particles": int(macro_particles), "record_step": int(record_step), "diffusion": str(diffusion)},
            "wake": {
                "noncausal_wake": bool(noncausal_wake),
                "wake_sign": float(wake_sign),
                "ifft_nout": int(ifft_nout),
                "freq_taper": str(freq_taper),
                "taper_frac": float(taper_frac),
                "wake_kernel": str(wake_kernel),
                "drive_factor": float(drive_factor),
                "start_sigma": float(start_sigma),
                "end_sigma": float(end_sigma),
                "dump_wake": bool(dump_wake),
                "wake_plot_range_sigma": float(wake_plot_range_sigma),
                "kick_mode": str(kick_mode),
            },
            "derived": {"T0_s": T0, "dt_step_s": dt_step, "a_damp_step": a_step, "a_damp_turn": a_turn},
        }
        with open(os.path.join(out_root, "params_used.json"), "w", encoding="utf-8") as f:
            json.dump(used, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    # 1) 阻抗 -> wake（CPU），再构造 centered kernel（CPU），最后搬到 GPU
    freq, Z = read_impedance_txt(impedance_path)
    if freq_taper == "hann":
        Z = apply_highfreq_hann_taper(Z, float(taper_frac))
    tau, wake_tau = impedance_to_wake(freq, Z, nout=(int(ifft_nout) or None))

    # 可选：构造伪 wake potential 做平滑（会引入一个“驱动束团”低通滤波）
    if wake_kernel == "wake_potential":
        sigma_t0 = float(rp.sigma_z0_m) / C_LIGHT
        tau, wake_tau = pseudo_wake_potential(
            tau,
            wake_tau,
            sigma_t=sigma_t0,
            drive_factor=float(drive_factor),
            start_sigma=float(start_sigma),
            end_sigma=float(end_sigma),
        )

    # 可选：保存 wake(tau) 图/数据（只保存一次）
    if bool(dump_wake):
        wake_csv = os.path.join(out_root, "wake_tau.csv")
        np.savetxt(
            wake_csv,
            np.column_stack([tau, wake_tau]),
            delimiter=",",
            header="tau_s,wake_V_per_C",
            comments="",
        )
        try:
            plt = _import_pyplot()

            sigma_t0 = float(rp.sigma_z0_m) / C_LIGHT
            rng = float(wake_plot_range_sigma) * sigma_t0
            m = np.abs(tau) <= rng
            tau_ps = tau[m] * 1e12
            w = wake_tau[m]

            fig, ax = plt.subplots(1, 1)
            ax.plot(tau_ps, w, lw=1.0)
            ax.set_xlabel(r"$\\tau$ (ps)")
            ax.set_ylabel(r"$W(\\tau)$ (V/C)")
            ax.grid(True, alpha=0.3)

            fig.savefig(os.path.join(out_root, "wake_tau.png"), bbox_inches="tight", dpi=900)
            plt.close(fig)
        except Exception:
            pass

    k_centered_np, dq = build_centered_kernel_from_wake(
        rp.q_min,
        rp.q_max,
        rp.grid_points,
        tau,
        wake_tau,
        rp.sigma_z0_m,
        noncausal=bool(noncausal_wake),
        wake_sign=float(wake_sign),
    )
    convolver = PICConvolver(cp.asarray(k_centered_np, dtype=cp.float64), dq=float(dq))

    # 2) 电流点
    if ItotalA is not None:
        Itotal = np.array([as_float(ItotalA)], dtype=float)
    else:
        if IminA is None or ImaxA is None:
            raise SystemExit("配置 current 必须提供 ItotalA（单点）或同时提供 IminA/ImaxA（扫描，总电流 A）")
        Itotal = np.linspace(as_float(IminA), as_float(ImaxA), int(nI))

    Ib_mA = Itotal / float(rp.h) * 1e3

    # 3) 循环运行并汇总
    rows = []
    for Ib in Ib_mA:
        sub = os.path.join(out_root, f"RING_Ib{Ib:.4g}mA")
        csv_path, png_path = run_one_current(
            rp,
            convolver,
            dq,
            float(Ib),
            sub,
            macro_particles=int(macro_particles),
            record_step=int(record_step),
            diffusion=str(diffusion),
            kick_mode=str(kick_mode),
            diag=diag,
        )

        # 末段均值±RMS（直接从 CSV 读最后 window_fraction）
        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        turns_arr = arr[:, 0]
        sigz_m = arr[:, 1]
        sigd = arr[:, 3]
        n = len(sigz_m)
        w = max(1, int(n * float(window_fraction)))
        sigz_tail = sigz_m[-w:]
        sigd_tail = sigd[-w:]
        sigz_rms = float(np.sqrt(np.mean(sigz_tail * sigz_tail)))
        sigd_rms = float(np.sqrt(np.mean(sigd_tail * sigd_tail)))
        rows.append(
            [
                float(Ib),
                float(np.mean(sigz_tail)),
                float(np.std(sigz_tail)),
                float(np.mean(sigd_tail)),
                float(np.std(sigd_tail)),
                sigz_rms,
                sigd_rms,
                float(w),
                float(turns_arr[-w]),
                float(turns_arr[-1]),
                float(record_step),
                float(window_fraction),
            ]
        )

    summary = np.asarray(rows, dtype=float)
    sum_csv = os.path.join(out_root, "scan_summary.csv")
    with open(sum_csv, "w", encoding="utf-8") as f:
        f.write(
            "Ib_mA_per_bunch,sigma_z_mean_m,sigma_z_std_m,sigma_delta_mean,sigma_delta_std,sigma_z_rms_m,sigma_delta_rms,tail_n_record,tail_turn_start,tail_turn_end,record_step,window_fraction\n"
        )
        for r in summary:
            f.write(
                f"{r[0]:.10g},{r[1]:.10e},{r[2]:.10e},{r[3]:.10e},{r[4]:.10e},{r[5]:.10e},{r[6]:.10e},{int(round(r[7]))},{r[8]:.10g},{r[9]:.10g},{int(round(r[10]))},{r[11]:.10g}\n"
            )

    sum_png = os.path.join(out_root, "scan_summary.png")
    try:
        plt = _import_pyplot()

        fig, ax = plt.subplots(1, 2, figsize=[12.8,4.8], sharex=True)
        ax[0].errorbar(summary[:, 0], summary[:, 1] * 1e3, yerr=summary[:, 2] * 1e3, fmt="o-", capsize=4)
        ax[0].set_ylabel(r"$\sigma_z$ (mm)")
        ax[0].grid(True, alpha=0.3)
        ax[1].errorbar(summary[:, 0], summary[:, 3] * 1e3, yerr=summary[:, 4] * 1e3, fmt="o-", capsize=4)
        ax[1].set_ylabel(r"$\sigma_\delta$ ($\times 10^{-3}$)")
        ax[1].set_xlabel("Bunch current (mA/bunch)")
        ax[1].grid(True, alpha=0.3)
        fig.savefig(sum_png, bbox_inches="tight", dpi=900)
        plt.close(fig)
    except Exception:
        pass

    print("完成。输出目录：", out_root)
    print("summary:", sum_csv)


if __name__ == "__main__":
    main()
