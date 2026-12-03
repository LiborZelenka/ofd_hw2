"""HW2B - ship steering: Kalman-filter unknown input observer + disturbance feedforward.

Runs tasks 1-5, writes figures to report/figs/, numbers to report/results.json and
report/results.tex (LaTeX macros) and LaTeX tables to report/tables/.
    uv run python run_all.py          (or  .venv/bin/python run_all.py)
"""
import dataclasses as dc
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms as mtrans
import numpy as np
from scipy.optimize import minimize_scalar

from hw2b.analysis import steady_state
from hw2b.step2_autopilot import simulate_autopilot
from hw2b.step3_kalman_uio import simulate_with_observer
from hw2b.step4_feedforward import ff_vector, optimal_ff, simulate_feedforward
from hw2b.step5_robustness import mismatch_frequencies
from hw2b.design import design_qd, ff_harm_threshold, rudder_noise_sd, worst_rms
from hw2b.kalman import observability_rank, steady_state_gain
from hw2b.model import Params, c2d_zoh, dop_tf, kf_model, ship_ct

OUT = Path(__file__).parent / "report"
FIG = OUT / "figs"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- plot style
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order
GREY, INK = "#8a8a8a", "#222222"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "lines.linewidth": 1.4, "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a",
    "axes.labelcolor": INK, "xtick.color": "#555555", "ytick.color": "#555555",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "font.family": "serif", "mathtext.fontset": "cm", "axes.unicode_minus": False,
})
W = 6.3   # report text width [in]


def logx(a, ticks=(0.3, 0.5, 0.7, 1, 1.4, 2, 3)):
    a.set_xscale("log")
    a.set_xticks(ticks, [f"{v:g}" for v in ticks])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def acf(x, nlag):
    x = np.asarray(x) - np.mean(x)
    r0 = np.dot(x, x) / len(x)
    return np.array([np.dot(x[k:], x[:len(x) - k]) / len(x) / r0 for k in range(nlag + 1)])


def sci(x, digits=2):
    """LaTeX (math mode, without $) scientific notation: 1.59\\cdot10^{-6}, or 10^{-3}."""
    if x == 0:
        return "0"
    m, e = f"{x:.{digits - 1}e}".split("e")
    e = int(e)
    if e in (-1, 0, 1):
        return f"{x:.{max(digits - 1 - e, 0)}f}"
    return rf"10^{{{e}}}" if float(m) == 1.0 else rf"{m}\cdot10^{{{e}}}"


def rms_ss(s):
    return float(np.sqrt(s["alpha"]["ms"]))


deg = np.degrees
RATIOS = (0.7, 1.0, 1.4)

# ============================================================ design point
p_nom = Params()
QD = design_qd(p_nom)                     # 5 deg rudder-noise cap -> q_d
QD_OLD = 1e-3                             # previous hand-picked value (for comparison)
p = dc.replace(p_nom, q_d=QD)
p_old = dc.replace(p_nom, q_d=QD_OLD)
wW = p.omega_w
R: dict[str, Any] = {"q_d": QD, "q_d_old": QD_OLD, "rudder_cap_deg": p.rudder_noise_cap_deg,
     "rudder_limit_deg": p.rudder_limit_deg, "sigma_e": p.sigma_e, "q_ship": p.q_ship}
T_SS = 600.0   # samples after this time are 'steady state' in simulations
c2 = np.array([[1.0, 0.0]])

# ============================================================ TASK 1
Ac, Bc, Ec = ship_ct(p)
Ad, Bd = c2d_zoh(Ac, np.hstack([Bc, Ec]), p.Ts)
R.update(k1=p.k1, k2=p.k2, k3=p.k3, Ts=p.Ts, omega_w=wW,
         Ad=Ad.tolist(), Bd=Bd[:, :1].tolist(), Ed=Bd[:, 1:].tolist())
b_u, a_u = dop_tf(Ad, Bd[:, :1], c2)
b_d, _ = dop_tf(Ad, Bd[:, 1:], c2)
b_cl, a_cl = dop_tf(Ad - p.K * Bd[:, :1] @ c2, p.K * Bd[:, :1], c2)
R.update(tf_b=b_u.tolist(), tf_a=a_u.tolist(), tf_bd=b_d.tolist(), tf_bcl=b_cl.tolist(), tf_acl=a_cl.tolist())

sim = simulate_autopilot(p, wW, T_end=80, noise=False, d_amp=0.0, r=1.0)
t = sim["t"]
ideal = 1 - (1 + t / p.tau) * np.exp(-t / p.tau)
R["step_max_dev"] = float(np.max(np.abs(sim["alpha"] - ideal)))
cl_poles = np.linalg.eigvals(Ad - p.K * Bd[:, :1] @ c2)
R["cl_poles_d"] = [complex(z) for z in cl_poles]
R["cl_poles_ideal"] = float(np.exp(-p.Ts / p.tau))

fig, ax = plt.subplots(1, 2, figsize=(W, 2.2))
tt = np.linspace(0, 80, 801)
ax[0].plot(tt, 1 - (1 + tt / p.tau) * np.exp(-tt / p.tau), color=GREY, lw=2.4,
           label=r"target $1/(1+10s)^2$")
ax[0].plot(t, sim["alpha"], color=C[0], lw=1.2, label=r"sampled loop, $T_s=0.5$ s")
ax[0].set(xlabel="t [s]", ylabel=r"$\alpha$ [rad]", title="Heading step response (r = 1 rad)")
ax[0].legend(loc="lower right")
ax[1].plot(t, sim["alpha"] - ideal, color=C[0])
ax[1].set(xlabel="t [s]", ylabel=r"$\Delta\alpha$ [rad]", title="Deviation from target")
save(fig, "task1_step")

# ============================================================ TASK 2
w = np.logspace(-2.3, 0.3, 400)
s_ = 1j * w
Gd = p.k3 / (s_ ** 2 + p.k1 * s_ + p.k2 * p.K)          # closed loop d -> alpha
Gd_ol = p.k3 / (s_ * (s_ + p.k1))                        # no autopilot (open loop)
R["Gd_ww_ct"] = float(abs(p.k3 / ((1j * wW) ** 2 + p.k1 * 1j * wW + p.k2 * p.K)))
R["Gd_ol_ww"] = float(abs(p.k3 / (1j * wW * (1j * wW + p.k1))))
R["sens"] = {}
for r in RATIOS:
    sw = 1j * r * wW
    R["sens"][str(r)] = float(abs(sw * (sw + p.k1) / (sw ** 2 + p.k1 * sw + p.K * p.k2)))
R["bandwidth"] = 1 / p.tau
s0 = {r: steady_state(p, r * wW, np.zeros(4)) for r in RATIOS}
R["nofb_amp"] = {str(r): s0[r]["alpha"]["amp"] for r in s0}
R["nofb_rms"] = {str(r): rms_ss(s0[r]) for r in s0}
R["nofb_delta_amp"] = s0[1.0]["delta"]["amp"]

sim2 = simulate_autopilot(p, wW, T_end=300, seed=1)
R["task2_sim_amp"] = float(np.max(np.abs(sim2["alpha"][sim2["t"] > 150])))

fig = plt.figure(figsize=(W, 3.6))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.35], hspace=0.15, wspace=0.3)
a = fig.add_subplot(gs[:, 0])
a.axvspan(0.7, 1.4, color=GREY, alpha=0.15, lw=0)
a.loglog(w / wW, np.abs(Gd_ol), color=GREY, lw=1.1, ls="--", label="no autopilot")
a.loglog(w / wW, np.abs(Gd), color=C[0], label=r"P autopilot, $K=2$")
a.axvline(p.tau ** -1 / wW, color=C[1], lw=0.9, ls="-.")
trans = mtrans.blended_transform_factory(a.transData, a.transAxes)
a.text(1.0, 0.78, r"test band $0.7$-$1.4\,\omega_w$", transform=trans, ha="center", va="center", rotation=90,
       fontsize=6.3, color="#444")
a.text(p.tau ** -1 / wW, 0.97, r"$1/\tau$", transform=trans, ha="right", va="top", fontsize=7, color=C[1])
logx(a, (0.1, 0.3, 1, 3))
a.set(xlabel=r"$\omega/\omega_w$", ylabel=r"$|\alpha/d|$ [rad]",
      title=r"Wave $d\to$ heading $\alpha$ (no FF)", ylim=(0.03, 30))
a.legend(loc="lower left", fontsize=6.5)
ax = [fig.add_subplot(gs[i, 1]) for i in range(3)]
ax[0].plot(sim2["t"], sim2["d"], color=C[1]); ax[0].set_ylabel(r"$d$ [-]")
ax[1].plot(sim2["t"], sim2["alpha"], color=C[0]); ax[1].set_ylabel(r"$\alpha$ [rad]")
ax[2].plot(sim2["t"], sim2["delta"], color=C[2]); ax[2].set_ylabel(r"$\delta$ [rad]")
ax[0].set_title(r"Response to $d=\sin(\omega_w t)$, $r=0$")
for a_ in ax[:2]:
    a_.tick_params(labelbottom=False)
ax[2].set_xlabel("t [s]")
save(fig, "task2_disturbance")

# ============================================================ TASK 3
A, B, Cm, Q, Rm = kf_model(p)
L, Pp, Pf = steady_state_gain(A, Cm, Q, Rm)
kf_poles = np.linalg.eigvals(A - A @ L @ Cm)
R.update(obs_rank=int(observability_rank(A, Cm)), L=L.ravel().tolist(),
         Pf_dd_sd=float(np.sqrt(Pf[2, 2])), Akf=A.tolist(), Bkf=B.ravel().tolist(),
         Qkf=Q.tolist(), kf_poles=[complex(z) for z in kf_poles],
         kf_poles_abs=np.abs(kf_poles).tolist(),
         kf_tau=sorted(set(np.round(-p.Ts / np.log(np.abs(kf_poles)), 6).tolist()), reverse=True))

sim3 = simulate_with_observer(p, wW, T_end=3000, seed=3)    # long run: the d error is strongly correlated
t3 = sim3["t"]
m3 = t3 > 1000.0
err = sim3["d"] - sim3["d_hat"]
sd_inf = np.sqrt(Pf[2, 2])
R["kf_conv_time"] = float(t3[np.where(np.abs(sim3["sd_d"] - sd_inf) > 0.01 * sd_inf)[0].max() + 1])
R["d_err_rms_sim"] = rms(err[m3])
R["d_err_sd_kf"] = float(np.mean(sim3["sd_d"][m3]))
R["d_err_rms_ss"] = float(np.sqrt(steady_state(p, wW, np.zeros(4))["d_err"]["ms"]))

fig, ax = plt.subplots(2, 1, figsize=(W, 3.6), gridspec_kw=dict(hspace=0.75))
ax[0].fill_between(t3, sim3["d_hat"] - 2 * sim3["sd_d"], sim3["d_hat"] + 2 * sim3["sd_d"],
                   color=C[0], alpha=0.18, lw=0, label=r"$\hat d \pm 2\sigma$")
ax[0].plot(t3, sim3["d"], color=GREY, lw=2.2, label=r"true $d$")
ax[0].plot(t3, sim3["d_hat"], color=C[0], lw=1.1, label=r"$\hat d(k|k)$")
ax[0].set(xlim=(0, 150), ylim=(-2.2, 2.6), xlabel="t [s]", ylabel=r"$d$ [-]",
          title="Disturbance estimate (start-up)")
ax[0].legend(ncol=3, loc="upper right", fontsize=7)
ax[1].plot(t3, err, color=C[1], lw=0.9, label=r"$d-\hat d$")
ax[1].plot(t3, 2 * sim3["sd_d"], color=INK, lw=0.9, ls="--", label=r"$\pm2\sqrt{P_{dd}(k|k)}$")
ax[1].plot(t3, -2 * sim3["sd_d"], color=INK, lw=0.9, ls="--")
yl = 5 * sd_inf
ax[1].set(xlim=(0, 1200), ylim=(-yl, 1.4 * yl), xlabel="t [s]", ylabel=r"$d-\hat d$ [-]",
          title="Estimation error vs. KF confidence bound")
ax[1].legend(ncol=2, loc="upper right", fontsize=7)
save(fig, "task3_kf")

# ---- consistency check: (A) truth generated by the KF noise model, (B) pure sinusoid
NLAG, SEEDS, TC = 60, range(5), 3000.0


def consistency(process_noise):
    rows = []
    for sd in SEEDS:
        v = simulate_with_observer(p, wW, T_end=TC, seed=100 + sd, process_noise=process_noise)
        m = v["t"] > 1000.0
        rho = acf(v["innov"][m], NLAG)
        band = 1.96 / np.sqrt(m.sum())
        rows.append(dict(rho=rho, band=band, out=int(np.sum(np.abs(rho[1:41]) > band)),
                         nis=float(np.mean(v["innov"][m] ** 2 / v["S"][m])),
                         sd_kf=float(np.mean(v["sd_d"][m])), err=rms((v["d"] - v["d_hat"])[m])))
    return rows


cons = {"A": consistency(True), "B": consistency(False)}
R["consistency"] = {k: dict(out=[r["out"] for r in v], out_mean=float(np.mean([r["out"] for r in v])),
                            nis=float(np.mean([r["nis"] for r in v])),
                            rho1=float(np.mean([r["rho"][1] for r in v])),
                            rho2=float(np.mean([r["rho"][2] for r in v])),
                            rho3=float(np.mean([r["rho"][3] for r in v])),
                            sd_kf=float(np.mean([r["sd_kf"] for r in v])),
                            err=float(np.sqrt(np.mean([r["err"] ** 2 for r in v]))))
                    for k, v in cons.items()}
R["consistency_seeds"] = len(SEEDS)
R["consistency_N"] = int((TC - 1000.0) / p.Ts)

fig, ax = plt.subplots(1, 1, figsize=(W, 2.3))
band = cons["A"][0]["band"]
ax.axhspan(-band, band, color=GREY, alpha=0.25, lw=0, label="95% whiteness band")
lag = np.arange(NLAG + 1)
for key, col, lab in (("A", C[2], "(A) truth = KF noise model"), ("B", C[0], r"(B) truth = pure $\sin(\omega_w t)$")):
    rr = np.mean([r["rho"] for r in cons[key]], axis=0)
    cc = R["consistency"][key]
    ax.plot(lag[1:], rr[1:], color=col, marker="o", ms=2.5, lw=1.1,
            label=rf"{lab}: NIS$={cc['nis']:.2f}$, $\sigma_{{KF}}={cc['sd_kf']:.4f}$, rms err$={cc['err']:.4f}$")
ax.axhline(0, color=INK, lw=0.6)
ax.set(xlabel="lag [samples]", ylabel=r"$\hat\rho_{\varepsilon\varepsilon}$ (mean of 5 runs)",
       title=r"Innovation whiteness: filter consistency check at $\omega_w$", xlim=(0, NLAG))
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.62), fontsize=7, ncol=1)
save(fig, "task3_consistency")

# ---- q_d trade-off: estimator frequency response + Pareto (rudder noise vs robustness)
R["qd_threshold_14"] = ff_harm_threshold(p, 1.4)
R["qd_threshold_07"] = ff_harm_threshold(p, 0.7)
R["rudder_sd_threshold_deg"] = float(deg(rudder_noise_sd(p_nom, R["qd_threshold_14"])))
qds = [1e-8, 1e-7, QD, 1e-5, QD_OLD]
ratios = np.logspace(np.log10(0.3), np.log10(3), 160)
fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw=dict(wspace=0.55))
for i, qd in enumerate(qds):
    pq = dc.replace(p, q_d=qd)
    H = np.array([(lambda s: s["d_hat"]["phasor"] / s["d_phasor"])(
        steady_state(pq, r * wW, np.zeros(4), noise=False)) for r in ratios])
    lab = rf"$q_d={sci(qd)}$" + (" (design)" if qd == QD else " (old)" if qd == QD_OLD else "")
    lw = 2.0 if qd == QD else 1.1
    ax[0].semilogx(ratios, np.abs(H), color=C[i], lw=lw, label=lab)
    ax[1].semilogx(ratios, np.degrees(np.unwrap(np.angle(H))), color=C[i], lw=lw)
for a_ in ax[:2]:
    a_.axvline(1, color=GREY, lw=0.8, ls="--")
    logx(a_, (0.3, 0.5, 1, 2, 3))
    a_.set_xlabel(r"$\omega/\omega_w$")
ax[0].set(ylabel=r"$|\hat d/d|$", title="Estimator gain", ylim=(0, 1.6))
ax[1].set(ylabel=r"$\angle \hat d/d$ [deg]", title="Estimator phase")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7,
           bbox_to_anchor=(0.5, -0.27))

grid = np.logspace(-9, -1, 41)
par_x = [deg(rudder_noise_sd(p_nom, q)) for q in grid]
par_y = [worst_rms(p_nom, q) for q in grid]
ax[2].loglog(par_x, par_y, color=C[0], marker="o", ms=2.0, lw=1.0)
ax[2].axvline(p.rudder_noise_cap_deg, color=C[1], lw=0.9, ls="--")
ax[2].axhline(rms_ss(s0[0.7]), color=GREY, lw=0.8, ls=":")
ax[2].text(60, rms_ss(s0[0.7]) * 1.12, "no FF", fontsize=6.5, color="#555")
pts = [(QD, "o", "design", (-5, -12), "right"), (QD_OLD, "s", "old", (6, 2), "left"),
       (R["qd_threshold_14"], "^", "FF harmless\nat $1.4\\omega_w$", (6, 0), "left")]
for q, mk, lab, off, ha in pts:
    x_, y_ = deg(rudder_noise_sd(p_nom, q)), worst_rms(p_nom, q)
    ax[2].plot(x_, y_, mk, ms=6, mfc="none", mec=INK)
    ax[2].annotate(lab, (x_, y_), textcoords="offset points", xytext=off, ha=ha, fontsize=6.2, color="#333")
ax[2].set(xlabel="rudder noise std [deg]", ylabel=r"worst rms $\alpha$ [rad]",
          title=r"Trade-off over $q_d$", ylim=(0.03, 2))
save(fig, "task3_qd")

R["qd_table"] = []
for qd in sorted({1e-7, 1e-6, QD, R["qd_threshold_14"], 1e-5, 1e-4, QD_OLD}):
    pq = dc.replace(p, q_d=qd)
    Fq, _ = optimal_ff(pq)
    ss = {r: steady_state(pq, r * wW, Fq) for r in RATIOS}
    R["qd_table"].append(dict(q_d=qd, sd_dhat=float(np.sqrt(ss[1.0]["d_hat"]["var"])),
                              sd_delta_deg=float(deg(np.sqrt(ss[1.0]["delta"]["var"]))),
                              **{f"rms_{r}": rms_ss(ss[r]) for r in ss},
                              worst=max(rms_ss(ss[r]) for r in ss)))

# ---- sensitivity to the assumed measurement noise
R["sigma_e_table"] = []
for se in (0.003, 0.01, 0.03):
    pe0 = dc.replace(p_nom, sigma_e=se)
    qde = design_qd(pe0)
    pe = dc.replace(pe0, q_d=qde)
    Fe, Je = optimal_ff(pe)
    sse = {r: steady_state(pe, r * wW, Fe) for r in RATIOS}
    R["sigma_e_table"].append(dict(sigma_e=se, q_d=qde, K_ff=float(Fe[2]),
                                   d_err=float(np.sqrt(steady_state(pe, wW, np.zeros(4))["d_err"]["ms"])),
                                   **{f"rms_{r}": rms_ss(sse[r]) for r in RATIOS}))

# ============================================================ TASK 4
Ks = np.linspace(0, 16, 161)
J_nf = [rms_ss(steady_state(p, wW, ff_vector(k), noise=False)) for k in Ks]
J_n = [rms_ss(steady_state(p, wW, ff_vector(k))) for k in Ks]
F_s, J_s = optimal_ff(p, kind="scalar")
F_s0, _ = optimal_ff(p, kind="scalar", noise=False)
F_v, J_v = optimal_ff(p, kind="vector")
ideal_s = steady_state(p, wW, ff_vector(10.0), noise=False, ff_true=True)
R.update(Kff_opt=float(F_s[2]), Kff_opt_nf=float(F_s0[2]), Kff_theory=p.k3 / p.k2,
         Kff_cos=float(p.k3 / p.k2 * np.cos(wW * p.Ts / 2)),
         rms_opt_scalar=float(np.sqrt(J_s)), rms_opt_vector=float(np.sqrt(J_v)),
         Fv=F_v[2:].tolist(), Fv_theory=[p.k3 / p.k2, p.k3 / p.k2 * p.Ts / 2],
         ideal_true_d_amp=ideal_s["alpha"]["amp"],
         zoh_phase_deg=float(np.degrees(wW * p.Ts / 2)))
ss_s = steady_state(p, wW, F_s)
ss_v = steady_state(p, wW, F_v)
R.update(opt_scalar_amp=ss_s["alpha"]["amp"], opt_scalar_sd=float(np.sqrt(ss_s["alpha"]["var"])),
         opt_vector_amp=ss_v["alpha"]["amp"], opt_vector_sd=float(np.sqrt(ss_v["alpha"]["var"])),
         delta_amp_ff=ss_s["delta"]["amp"], delta_sd_ff=float(np.sqrt(ss_s["delta"]["var"])),
         delta_sd_noff=float(np.sqrt(s0[1.0]["delta"]["var"])),
         delta_sd_ff_deg=float(deg(np.sqrt(ss_s["delta"]["var"]))),
         delta_sd_noff_deg=float(deg(np.sqrt(s0[1.0]["delta"]["var"]))),
         delta_sd_vec_deg=float(deg(np.sqrt(ss_v["delta"]["var"]))),
         delta_amp_ff_deg=float(deg(ss_s["delta"]["amp"])),
         delta_amp_noff_deg=float(deg(s0[1.0]["delta"]["amp"])),
         delta_sd_ff_old_deg=float(deg(rudder_noise_sd(p_nom, QD_OLD))),
         reduction_ww=float(1 - np.sqrt(J_s) / rms_ss(s0[1.0])))

rhos = np.logspace(-6, -1, 26)
K_rho = []
for rr in rhos:
    Jr = lambda k: (lambda s: s["alpha"]["ms"] + rr * s["delta"]["ms"])(steady_state(p, wW, ff_vector(k)))
    K_rho.append(minimize_scalar(Jr, bounds=(0, 20), method="bounded").x)  # type: ignore[attr-defined]
R["K_rho"] = {f"{rr:.0e}": float(k) for rr, k in zip(rhos[::5], K_rho[::5])}

fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw=dict(wspace=0.35))
ax[0].semilogy(Ks, J_n, color=C[0], label=r"scalar $K_{ff}$, with noise")
ax[0].semilogy(Ks, J_nf, color=C[1], lw=1.0, ls="--", label="scalar, noise-free")
ax[0].axhline(np.sqrt(J_v), color=C[2], lw=1.1, label=r"two-gain $[k_d,\,k_{\dot d}]$")
ax[0].axhline(rms_ss(s0[1.0]), color=GREY, lw=1.0, ls=":", label="no FF")
ax[0].plot(F_s[2], np.sqrt(J_s), "o", color=INK, ms=4)
ax[0].annotate(rf"$K_{{ff}}^*={F_s[2]:.3f}$", (F_s[2], np.sqrt(J_s)), xytext=(6, -12),
               textcoords="offset points", fontsize=7.5)
ax[0].set(xlabel=r"$K_{ff}$", ylabel=r"rms $\alpha$ [rad]", title=r"Steady-state cost at $\omega_w$",
          ylim=(1e-3, 3))
ax[0].legend(loc="upper right", fontsize=6.5)
ax[1].semilogx(rhos, K_rho, color=C[0], marker="o", ms=2.5)
ax[1].axhline(p.k3 / p.k2, color=GREY, ls="--", lw=0.9)
ax[1].annotate(r"$k_3/k_2$", (rhos[0], p.k3 / p.k2), xytext=(2, 3), textcoords="offset points",
               fontsize=7, color="#555")
ax[1].set(xlabel=r"rudder weight $\rho$", ylabel=r"$K_{ff}^*$",
          title=r"$\min\ E[\alpha^2]+\rho E[\delta^2]$")
save(fig, "task4_gain")

T4 = 800
sims4 = {"no FF": simulate_feedforward(p, wW, None, T_end=T4, seed=4),
         rf"$K_{{ff}}^*={F_s[2]:.2f}$": simulate_feedforward(p, wW, F_s, T_end=T4, seed=4),
         rf"two-gain $[{F_v[2]:.2f},{F_v[3]:.2f}]$": simulate_feedforward(p, wW, F_v, T_end=T4, seed=4)}
R["sim4_rms"] = {k: rms(v["alpha"][v["t"] > T_SS]) for k, v in sims4.items()}
R["sim4_rms_list"] = list(R["sim4_rms"].values())
fig, ax = plt.subplots(2, 2, figsize=(W, 4.2), gridspec_kw=dict(hspace=0.6, wspace=0.3))
for i, (k, v) in enumerate(sims4.items()):
    ax[0, 0].plot(v["t"], v["alpha"], color=C[i], lw=1.4 if i == 0 else 1.1, label=k)
    if i:
        ax[0, 1].plot(v["t"], v["alpha"], color=C[i], lw=1.0)
    Fi = [None, F_s, F_v][i]
    dn = v["delta"] - simulate_feedforward(p, wW, Fi, T_end=T4, seed=4, noise=False)["delta"]
    if i < 2:
        ax[1, 0].plot(v["t"], deg(dn), color=C[i], lw=0.9 if i else 1.2)
ax[0, 0].set(xlim=(0, 300), xlabel="t [s]", ylabel=r"$\alpha$ [rad]", title="Heading, start-up")
ax[0, 1].set(xlim=(T4 - 120, T4), xlabel="t [s]", ylabel=r"$\alpha$ [rad]", title="Heading with FF, steady state")
ax[1, 0].set(xlim=(T4 - 120, T4), xlabel="t [s]", ylabel=r"$\delta-\delta_{\mathrm{noise\text{-}free}}$ [deg]",
             title="Rudder noise component", ylim=(-4 * R["delta_sd_ff_deg"], 4 * R["delta_sd_ff_deg"]))
v = list(sims4.values())[1]
ax[1, 1].plot(v["t"], -p.k3 / p.k2 * v["d"], color=GREY, lw=2.0, label=r"$-(k_3/k_2)\,d$")
ax[1, 1].plot(v["t"], -F_s[2] * v["d_hat"], color=C[1], lw=1.0, label=r"$-K_{ff}^*\hat d$")
ax[1, 1].set(xlim=(0, 150), ylim=(-14, 19), xlabel="t [s]", ylabel=r"$\delta_{ff}$ [rad]",
             title="Feedforward term, start-up")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7,
           bbox_to_anchor=(0.5, 0.95))
ax[1, 1].legend(loc="upper right", ncol=2, fontsize=6.5)
save(fig, "task4_time")

# ---- rudder saturation demo (+-35 deg)
LIM = np.radians(p.rudder_limit_deg)
TS5 = 900
R["saturation"] = {}
fig, ax = plt.subplots(2, 2, figsize=(W, 3.9), gridspec_kw=dict(hspace=0.7, wspace=0.32))
for j, da in enumerate((1.0, 0.05)):
    runs = {"no FF": simulate_feedforward(p, wW, None, T_end=TS5, seed=6, d_amp=da, delta_limit=LIM),
            r"FF $K_{ff}^*$": simulate_feedforward(p, wW, F_s, T_end=TS5, seed=6, d_amp=da, delta_limit=LIM)}
    lin = simulate_feedforward(p, wW, F_s, T_end=TS5, seed=6, d_amp=da)
    mm = runs["no FF"]["t"] > T_SS
    R["saturation"][str(da)] = dict(
        noff_sat=rms(runs["no FF"]["alpha"][mm]), ff_sat=rms(runs[r"FF $K_{ff}^*$"]["alpha"][mm]),
        ff_lin=rms(lin["alpha"][mm]),
        noff_lin=rms_ss(steady_state(p, wW, np.zeros(4), d_amp=da)),
        sat_frac=float(np.mean(np.abs(runs[r"FF $K_{ff}^*$"]["delta"][mm]) >= LIM - 1e-12)))
    for i, (k, v) in enumerate(runs.items()):
        ax[0, j].plot(v["t"], v["alpha"], color=[GREY, C[0]][i], lw=[1.4, 1.0][i], label=k)
        ax[1, j].plot(v["t"], deg(v["delta"]), color=[GREY, C[0]][i], lw=[1.4, 0.8][i])
    for sgn in (-1, 1):
        ax[1, j].axhline(sgn * p.rudder_limit_deg, color=C[1], lw=0.8, ls="--")
    ax[0, j].set(xlim=(0, 300), xlabel="t [s]", ylabel=r"$\alpha$ [rad]",
                 title=rf"Heading, $|d|={da:g}$, rudder $\pm{p.rudder_limit_deg:g}^\circ$")
    ax[1, j].set(xlim=(0, 300), xlabel="t [s]", ylabel=r"$\delta$ [deg]", title=rf"Rudder, $|d|={da:g}$",
                 ylim=(-50, 50))
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7,
           bbox_to_anchor=(0.5, 0.96))
save(fig, "task4_saturation")

# ============================================================ TASK 5
ratios = np.logspace(np.log10(0.3), np.log10(3), 200)
# reading (a): true wave frequency varies, KF generator fixed at omega_w
curves_a = [
    ("no feedforward", lambda r: steady_state(p, r * wW, np.zeros(4)), GREY, 1.6, "-"),
    (rf"UIO $q_d={sci(QD)}$ (design, $5^\circ$)", lambda r: steady_state(p, r * wW, F_s), C[0], 2.0, "-"),
    (rf"UIO $q_d={sci(QD_OLD)}$ (old, ${R['delta_sd_ff_old_deg']:.0f}^\circ$)",
     lambda r: steady_state(p_old, r * wW, F_s), C[1], 1.1, "-"),
    (r"ideal FF on true $d$ (ZOH limit)",
     lambda r: steady_state(p, r * wW, ff_vector(10.0), ff_true=True), INK, 0.9, ":"),
]
# reading (b): KF generator frequency varies, true wave at omega_w
curves_b = [
    ("no feedforward", lambda r: steady_state(p, wW, np.zeros(4), omega_model=r * wW), GREY, 1.6, "-"),
    ("design", lambda r: steady_state(p, wW, F_s, omega_model=r * wW), C[0], 2.0, "-"),
    ("old", lambda r: steady_state(p_old, wW, F_s, omega_model=r * wW), C[1], 1.1, "-"),
]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=0.3))
for a_, curves in ((ax[0], curves_a), (ax[1], curves_b)):
    for lab, f, col, lw, ls in curves:
        a_.loglog(ratios, [rms_ss(f(r)) for r in ratios], color=col, lw=lw, ls=ls, label=lab)
    for r in RATIOS:
        a_.axvline(r, color=GREY, lw=0.7, ls="--")
    logx(a_)
    a_.set(ylabel=r"rms $\alpha$ [rad]", ylim=(1e-3, 3))
ax[0].set(xlabel=r"true $\omega/\omega_w$  (KF generator at $\omega_w$)", title="(a) wave frequency changes")
ax[1].set(xlabel=r"KF generator $\omega_m/\omega_w$  (true wave at $\omega_w$)", title="(b) KF model frequency changes")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7,
           bbox_to_anchor=(0.5, -0.2))
save(fig, "task5_freq")


def robust_row(r, reading):
    om_t, om_m = mismatch_frequencies(p, r, reading)
    a0 = steady_state(p, om_t, np.zeros(4), omega_model=om_m)
    a1 = steady_state(p, om_t, F_s, omega_model=om_m)
    a2 = steady_state(p, om_t, F_v, omega_model=om_m)
    ao = steady_state(p_old, om_t, F_s, omega_model=om_m)
    Fr, Jr = optimal_ff(p, om_t, omega_model=om_m)
    H = a1["d_hat"]["phasor"] / a1["d_phasor"]
    return dict(no_ff=rms_ss(a0), ff=rms_ss(a1), ff_vec=rms_ss(a2), ff_old=rms_ss(ao),
                K_reopt=float(Fr[2]), ff_reopt=float(np.sqrt(Jr)),
                est_gain=float(abs(H)), est_phase=float(np.degrees(np.angle(H))),
                change=float(rms_ss(a1) / rms_ss(a0) - 1), change_old=float(rms_ss(ao) / rms_ss(a0) - 1))


R["robust"] = {str(r): robust_row(r, "a") for r in RATIOS}
R["robust_b"] = {str(r): robust_row(r, "b") for r in RATIOS}

T5 = 900
fig, ax = plt.subplots(2, 2, figsize=(W, 4.2), gridspec_kw=dict(hspace=0.85, wspace=0.3))
R["sim5"] = {}
inn = {}
for jcol, r in enumerate((0.7, 1.4)):
    v0 = simulate_feedforward(p, r * wW, None, T_end=T5, seed=5)
    v1 = simulate_feedforward(p, r * wW, F_s, T_end=T5, seed=5)
    mm = v1["t"] > T_SS
    R["sim5"][str(r)] = dict(no_ff=rms(v0["alpha"][mm]), ff=rms(v1["alpha"][mm]))
    ax[0, jcol].plot(v0["t"], v0["alpha"], color=GREY, lw=1.4, label="no FF")
    ax[0, jcol].plot(v1["t"], v1["alpha"], color=C[0], lw=1.1, label=r"UIO + $K_{ff}^*$")
    ax[0, jcol].set(xlim=(0, 400), xlabel="t [s]", ylabel=r"$\alpha$ [rad]",
                    title=rf"Heading, true $\omega={r}\,\omega_w$")
    ax[1, jcol].plot(v1["t"], v1["d"], color=GREY, lw=2.0, label=r"true $d$")
    ax[1, jcol].plot(v1["t"], v1["d_hat"], color=C[1], lw=1.0, label=r"$\hat d$")
    ax[1, jcol].set(xlim=(T5 - 150, T5), xlabel="t [s]", ylabel=r"$d$ [-]",
                    title=rf"Estimate (steady state), $\omega={r}\,\omega_w$")
    inn[r] = v1["innov"][mm]
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7,
           bbox_to_anchor=(0.5, 0.95))
ax[1, 0].legend(loc="lower center", bbox_to_anchor=(1.12, 1.16), ncol=2, fontsize=7)
save(fig, "task5_time")

v_nom = simulate_feedforward(p, wW, F_s, T_end=T5, seed=5)
inn[1.0] = v_nom["innov"][v_nom["t"] > T_SS]
fig, ax = plt.subplots(1, 1, figsize=(W * 0.7, 2.1))
for i, r in enumerate(RATIOS):
    rr = acf(inn[r], 60)
    R.setdefault("innov_rms", {})[str(r)] = rms(inn[r])
    ax.plot(np.arange(61), rr, color=[C[1], C[0], C[2]][i], lw=1.2, label=rf"$\omega={r}\,\omega_w$")
ax.axhspan(-1.96 / np.sqrt(len(inn[1.0])), 1.96 / np.sqrt(len(inn[1.0])), color=GREY, alpha=0.25, lw=0)
ax.set(xlabel="lag [samples]", ylabel=r"$\hat\rho_{\varepsilon\varepsilon}$",
       title="Innovation autocorrelation under frequency mismatch")
ax.legend(loc="upper right", fontsize=6.5)
save(fig, "task5_innov")

# ============================================================ self-checks
def close(a, b, tol):
    return abs(a / b - 1) < tol


assert close(R["d_err_rms_sim"], R["d_err_rms_ss"], 0.10), "sim vs steady state: d error"
assert close(R["sim4_rms_list"][1], R["rms_opt_scalar"], 0.10), "sim vs steady state: task 4"
for r in ("0.7", "1.4"):
    assert close(R["sim5"][r]["ff"], R["robust"][r]["ff"], 0.10), f"sim vs steady state: task 5 ({r})"
cA: dict[str, Any] = R["consistency"]["A"]
assert 0.9 < cA["nis"] < 1.1 and cA["out_mean"] <= 5, f"KF consistency check failed: {cA}"
assert close(cA["err"], cA["sd_kf"], 0.15), "KF consistency: actual error vs P_dd"
assert abs(R["delta_sd_ff_deg"] - p.rudder_noise_cap_deg) < 0.1, "design point does not meet the rudder cap"

# ============================================================ export: JSON + macros
json.dump(R, open(OUT / "results.json", "w"), indent=1, default=lambda o: str(o))


def mac(name, val, fmt="{:.3g}"):
    s = val if isinstance(val, str) else fmt.format(val)
    if "\\%" not in s:
        s = f"\\ensuremath{{{s}}}"     # usable both in text and in math mode
    return f"\\newcommand{{\\{name}}}{{{s}}}\n"


def pct(x, table=False):
    return f"${x * 100:+.0f}$\\%" if table else f"\\ensuremath{{{x * 100:+.0f}}}\\%"


rb, rbb, cs = R["robust"], R["robust_b"], R["consistency"]
z1 = cl_poles[np.argmax(cl_poles.imag)]
tex = "".join([
    "% generated by run_all.py - do not edit\n",
    mac("kOne", p.k1), mac("kTwo", p.k2), mac("kThree", p.k3), mac("omegaW", wW, "{:.4f}"),
    mac("Ts", p.Ts, "{:g}"), mac("Tw", p.Tw, "{:g}"), mac("tauCL", p.tau, "{:g}"), mac("Kp", p.K, "{:g}"),
    mac("sigmaE", p.sigma_e, "{:g}"), mac("sigmaEdeg", deg(p.sigma_e), "{:.2f}"),
    mac("qShip", sci(p.q_ship)), mac("qD", sci(QD, 3)), mac("qDold", sci(QD_OLD)),
    mac("rudderCap", p.rudder_noise_cap_deg, "{:g}"), mac("rudderLim", p.rudder_limit_deg, "{:g}"),
    mac("qDthr", sci(R["qd_threshold_14"], 2)), mac("qDthrSeven", sci(R["qd_threshold_07"], 2)),
    mac("rudderThr", R["rudder_sd_threshold_deg"], "{:.1f}"),
    # task 1
    mac("Phione", Ad[0, 1], "{:.4f}"), mac("Phitwo", Ad[1, 1], "{:.4f}"),
    mac("Gamone", sci(Bd[0, 0], 4)), mac("Gamtwo", sci(Bd[1, 0], 4)),
    mac("GamDone", sci(Bd[0, 1], 4)), mac("GamDtwo", sci(Bd[1, 1], 4)),
    mac("tfbOne", sci(b_u[1], 4)), mac("tfbTwo", sci(b_u[2], 4)),
    mac("tfaOne", -a_u[1], "{:.5f}"), mac("tfaTwo", a_u[2], "{:.5f}"),
    mac("tfbclOne", sci(b_cl[1], 4)), mac("tfbclTwo", sci(b_cl[2], 4)),
    mac("tfaclOne", -a_cl[1], "{:.5f}"), mac("tfaclTwo", a_cl[2], "{:.5f}"),
    mac("clPoleRe", z1.real, "{:.4f}"), mac("clPoleIm", z1.imag, "{:.4f}"),
    mac("clPoleIdeal", R["cl_poles_ideal"], "{:.4f}"),
    mac("stepDev", sci(R["step_max_dev"])),
    # task 2
    mac("GdAmp", R["Gd_ww_ct"], "{:.3f}"), mac("GdAmpDeg", deg(R["Gd_ww_ct"]), "{:.1f}"),
    mac("GdOL", R["Gd_ol_ww"], "{:.3f}"),
    mac("SensA", R["sens"]["0.7"], "{:.3f}"), mac("SensB", R["sens"]["1.0"], "{:.3f}"),
    mac("SensC", R["sens"]["1.4"], "{:.3f}"), mac("bandwidth", R["bandwidth"], "{:g}"),
    mac("simAmpTwo", R["task2_sim_amp"], "{:.3f}"), mac("simAmpTwoDeg", deg(R["task2_sim_amp"]), "{:.1f}"),
    mac("noffRms", R["nofb_rms"]["1.0"], "{:.3f}"), mac("noffAmp", R["nofb_amp"]["1.0"], "{:.3f}"),
    mac("deltaAmpNoFF", R["nofb_delta_amp"], "{:.2f}"), mac("deltaAmpNoFFdeg", R["delta_amp_noff_deg"], "{:.0f}"),
    # task 3
    mac("obsRank", R["obs_rank"], "{:d}"),
    mac("kfTauSlow", R["kf_tau"][0], "{:.1f}"), mac("kfTauFast", R["kf_tau"][-1], "{:.1f}"),
    mac("kfConv", R["kf_conv_time"], "{:.0f}"),
    mac("derrSim", R["d_err_rms_sim"], "{:.4f}"), mac("derrSS", R["d_err_rms_ss"], "{:.4f}"),
    mac("derrKF", R["d_err_sd_kf"], "{:.4f}"),
    mac("consSeeds", R["consistency_seeds"], "{:d}"), mac("consN", R["consistency_N"], "{:d}"),
    *[mac(f"cons{k}{n}", cs[k][key], fm) for k in ("A", "B")
      for n, key, fm in (("Out", "out_mean", "{:.1f}"), ("Nis", "nis", "{:.2f}"), ("RhoOne", "rho1", "{:.3f}"),
                         ("Sd", "sd_kf", "{:.4f}"), ("Err", "err", "{:.4f}"))],
    # task 4
    mac("KffOpt", R["Kff_opt"], "{:.3f}"), mac("KffOptNF", R["Kff_opt_nf"], "{:.3f}"),
    mac("KffCos", R["Kff_cos"], "{:.3f}"),
    mac("FvD", R["Fv"][0], "{:.3f}"), mac("FvDd", R["Fv"][1], "{:.3f}"),
    mac("rmsOptS", R["rms_opt_scalar"], "{:.4f}"), mac("rmsOptV", R["rms_opt_vector"], "{:.4f}"),
    mac("ampOptS", R["opt_scalar_amp"], "{:.4f}"), mac("ampOptV", sci(R["opt_vector_amp"])),
    mac("sdOptS", R["opt_scalar_sd"], "{:.4f}"), mac("sdOptV", R["opt_vector_sd"], "{:.4f}"),
    mac("idealAmp", R["ideal_true_d_amp"], "{:.4f}"), mac("zohPhase", R["zoh_phase_deg"], "{:.1f}"),
    mac("reductionWw", f"\\ensuremath{{{R['reduction_ww'] * 100:.0f}}}\\%"),
    mac("deltaAmpFF", R["delta_amp_ff"], "{:.2f}"), mac("deltaAmpFFdeg", R["delta_amp_ff_deg"], "{:.0f}"),
    mac("deltaSdFFdeg", R["delta_sd_ff_deg"], "{:.1f}"), mac("deltaSdNoFFdeg", R["delta_sd_noff_deg"], "{:.1f}"),
    mac("deltaSdVecdeg", R["delta_sd_vec_deg"], "{:.1f}"), mac("deltaSdOlddeg", R["delta_sd_ff_old_deg"], "{:.0f}"),
    *[mac(f"sat{n}{k}", R["saturation"][da][key], "{:.4f}") for n, da in (("Big", "1.0"), ("Small", "0.05"))
      for k, key in (("NoFF", "noff_sat"), ("FF", "ff_sat"), ("Lin", "ff_lin"), ("NoFFlin", "noff_lin"))],
    mac("satFracBig", f"\\ensuremath{{{R['saturation']['1.0']['sat_frac'] * 100:.0f}}}\\%"),
    # task 5
    *[mac(f"rob{n}{k}", d[r][key], fm) if not callable(fm) else mac(f"rob{n}{k}", fm(d[r][key]))
      for n, d, r in (("A", rb, "0.7"), ("B", rb, "1.0"), ("C", rb, "1.4"), ("bA", rbb, "0.7"), ("bC", rbb, "1.4"))
      for k, key, fm in (("No", "no_ff", "{:.3f}"), ("FF", "ff", "{:.3f}"), ("Vec", "ff_vec", "{:.3f}"),
                         ("Old", "ff_old", "{:.3f}"), ("K", "K_reopt", "{:.2f}"), ("Re", "ff_reopt", "{:.3f}"),
                         ("G", "est_gain", "{:.2f}"), ("Ph", "est_phase", "{:+.0f}"),
                         ("Chg", "change", pct), ("ChgOld", "change_old", pct))],
])
(OUT / "results.tex").write_text(tex)

# ============================================================ export: tables
def tabular(cols, header, rows):
    return ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n"
            + "".join(" & ".join(r) + " \\\\\n" for r in rows) + "\\bottomrule\n\\end{tabular}\n")


(TAB / "assumptions.tex").write_text(tabular("lll", ["Quantity", "Value", "Reason"], [
    ["sampling period $T_s$", f"{p.Ts:g} s", r"60 samples per wave period, 20 per $\tau$"],
    [r"heading sensor noise $\sigma_e$", rf"{p.sigma_e:g} rad (${deg(p.sigma_e):.2f}^\circ$)",
     "not specified; gyrocompass-grade"],
    [r"ship model error PSD $q_\alpha$", f"${sci(p.q_ship)}$", "tiny, keeps the filter well posed"],
    [r"disturbance generator PSD $q_d$", f"${sci(QD, 3)}$", rf"rudder-noise cap ${p.rudder_noise_cap_deg:g}^\circ$ (Sec.~4)"],
    [r"disturbance amplitude $|d|$", "1", "as in the assignment (normalised)"],
    [r"reference $r$", "0", "linear system: no loss of generality"],
    ["rudder limit", rf"$\pm{p.rudder_limit_deg:g}^\circ$", "saturation demo only"],
]))

kf_tau = R["kf_tau"]
(TAB / "kf_design.tex").write_text(tabular("lc", ["Quantity", "Value"], [
    [r"steady-state gain $L^T$", "$[" + ",\\ ".join(f"{x:.4g}" for x in L.ravel()) + "]$"],
    [r"filter poles $|z|$", "$" + ",\\ ".join(f"{x:.4f}" for x in sorted(set(np.round(np.abs(kf_poles), 4)), reverse=True)) + "$"],
    ["time constants", "$" + ",\\ ".join(f"{x:.1f}" for x in kf_tau) + "$ s"],
    [r"$\sqrt{P_{dd}(k|k)}$ (steady state)", f"${np.sqrt(Pf[2, 2]):.4f}$"],
    [r"actual rms of $d-\hat d$", f"${R['d_err_rms_ss']:.4f}$"],
    [r"$P(k|k)$ converged (1\,\%) after", f"{R['kf_conv_time']:.0f} s"],
]))

(TAB / "consistency.tex").write_text(tabular("lcc", ["", r"(A) truth = KF noise model", r"(B) pure sinusoid"], [
    [r"lags 1--40 outside 95\,\% band (exp.\ $\approx 2$)", f"{cs['A']['out_mean']:.1f}", f"{cs['B']['out_mean']:.1f}"],
    [r"$\hat\rho_{\varepsilon\varepsilon}(1),\ \hat\rho(2),\ \hat\rho(3)$",
     f"${cs['A']['rho1']:+.3f},\\ {cs['A']['rho2']:+.3f},\\ {cs['A']['rho3']:+.3f}$",
     f"${cs['B']['rho1']:+.3f},\\ {cs['B']['rho2']:+.3f},\\ {cs['B']['rho3']:+.3f}$"],
    [r"NIS $=\overline{\varepsilon^2/S}$ (expected 1)", f"{cs['A']['nis']:.3f}", f"{cs['B']['nis']:.3f}"],
    [r"KF $\sqrt{P_{dd}}$", f"{cs['A']['sd_kf']:.4f}", f"{cs['B']['sd_kf']:.4f}"],
    [r"actual rms $d-\hat d$", f"{cs['A']['err']:.4f}", f"{cs['B']['err']:.4f}"],
]))

(TAB / "qd_tradeoff.tex").write_text(tabular("lcccccc", [
    "$q_d$", r"std $\hat d$", r"rudder std", r"$0.7\omega_w$", r"$\omega_w$", r"$1.4\omega_w$", "worst"],
    [[f"${sci(r['q_d'])}$" + (" (design)" if r["q_d"] == QD else " (old)" if r["q_d"] == QD_OLD
                              else " (thr.)" if r["q_d"] == R["qd_threshold_14"] else ""),
      f"{r['sd_dhat']:.4f}", f"${r['sd_delta_deg']:.1f}^\\circ$",
      *[f"{r[f'rms_{x}']:.3f}" for x in RATIOS], f"{r['worst']:.3f}"] for r in R["qd_table"]]
    + [["no FF", "--", f"${R['delta_sd_noff_deg']:.1f}^\\circ$", *[f"{R['nofb_rms'][str(x)]:.3f}" for x in RATIOS],
        f"{max(R['nofb_rms'].values()):.3f}"]]))

(TAB / "sigma_e.tex").write_text(tabular("cccccccc", [
    r"$\sigma_e$ [rad]", r"$q_d$ (cap)", r"$K_{ff}^*$", r"rms $d-\hat d$",
    r"$0.7\omega_w$", r"$\omega_w$", r"$1.4\omega_w$", ""],
    [[f"{r['sigma_e']:g}", f"${sci(r['q_d'])}$", f"{r['K_ff']:.3f}", f"{r['d_err']:.4f}",
      *[f"{r[f'rms_{x}']:.3f}" for x in RATIOS], "(design)" if r["sigma_e"] == p.sigma_e else ""]
     for r in R["sigma_e_table"]]))


def robust_table(d, first):
    return tabular("lcccccccc", [first, r"$|\hat d/d|$", r"$\angle$ [deg]", "no FF", r"FF $K_{ff}^*$", "change",
                                 "two-gain", r"re-opt.\ $K_{ff}$", f"old $q_d$"],
                   [[rf"${r}\,\omega_w$", f"{d[r]['est_gain']:.2f}", f"${d[r]['est_phase']:+.0f}$",
                     f"{d[r]['no_ff']:.3f}", f"{d[r]['ff']:.3f}", pct(d[r]["change"], table=True), f"{d[r]['ff_vec']:.3f}",
                     f"{d[r]['ff_reopt']:.3f} ({d[r]['K_reopt']:.2f})", f"{d[r]['ff_old']:.3f}"]
                    for r in d])


(TAB / "robust_a.tex").write_text(robust_table(rb, r"true $\omega$"))
(TAB / "robust_b.tex").write_text(robust_table(rbb, r"KF $\omega_m$"))

(TAB / "saturation.tex").write_text(tabular("lcccc", [
    r"$|d|$", "no FF (linear)", r"no FF, $\pm35^\circ$", r"FF (linear)", r"FF, $\pm35^\circ$"],
    [[f"{da}", f"{v['noff_lin']:.4f}", f"{v['noff_sat']:.4f}", f"{v['ff_lin']:.4f}", f"{v['ff_sat']:.4f}"]
     for da, v in R["saturation"].items()]))

print(json.dumps({k: R[k] for k in ("q_d", "qd_threshold_14", "rudder_sd_threshold_deg", "Kff_opt", "Fv",
                                    "rms_opt_scalar", "rms_opt_vector", "delta_sd_ff_deg", "robust", "robust_b",
                                    "consistency", "saturation", "sigma_e_table", "kf_tau", "kf_conv_time",
                                    "sens", "step_max_dev")}, indent=1, default=str))
