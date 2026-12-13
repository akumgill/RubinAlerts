#!/usr/bin/env python
"""Where in redshift does a Magellan/LLAMAS spectrum buy the most dark energy?

Motivated by the Lazuli allocation review (2026-11-17), which gave Saul
Perlmutter's z~2 programme zero hours on the grounds that "there's no dark
energy signature at redshift of 2 ... the real imperative is moderate Z".
That verdict is about where the INFORMATION lives, and is instrument
independent. Where you can AFFORD to buy it is not: it depends on how
exposure time scales with magnitude, which differs between a space telescope
and a 6.5 m under sky background.

This script computes, for our own ETC, the marginal value of a spectrum as

    value_rate(z) = F(z) * V(z) / T_exp(z)

  F(z)  Fisher information per SN on (w0, wa) in a flat CPL cosmology,
        with sigma_mu = intrinsic scatter (distances come from the
        photometric SALT2 fit, so sigma is ~z-independent);
  V(z)  the existing sample-density value from config.ScoreConfig;
  T     our exposure-time model plus measured overhead.

The ranking already divides by T_exp (score_rate), so the piece MISSING from
the scorer is F(z), not F/T -- adding F/T would charge the cost twice.

The exponent alpha in T ~ 10^(alpha * dm) is the open question: alpha = 0.4
(source limited, what core.magellan_planning currently uses) and alpha = 0.8
(background limited, correct for faint targets against sky) give opposite
advice about the faint end. Both are plotted.

Usage: python docs/analysis/redshift_value.py [--outdir docs/analysis]
"""
from __future__ import annotations
import argparse, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H0, OM = 70.0, 0.3
SIGMA_MU = 0.12          # intrinsic scatter, mag
OVERHEAD_MIN = 7.0       # calibrated 2026-11 against real plans
R_AT_Z029 = 21.5         # our funnel: Rubin r = 21.5 reaches z = 0.29
CUT_NOW, CUT_PROPOSED = 21.5, 22.5


def mu_cpl(z, w0=-1.0, wa=0.0, n=4001):
    """Distance modulus for flat CPL dark energy (numerical, no wa in astropy)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    zz = np.linspace(0.0, float(z.max()), n)
    rho_de = (1 + zz) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * zz / (1 + zz))
    E = np.sqrt(OM * (1 + zz) ** 3 + (1 - OM) * rho_de)
    integ = np.concatenate([[0.0], np.cumsum(np.diff(zz) / (0.5 * (E[1:] + E[:-1])))])
    dl = (1 + z) * np.interp(z, zz, integ) * (299792.458 / H0)
    return 5 * np.log10(dl) + 25


def fisher(z, h=0.02):
    """Normalised Fisher information per SN on w0 and wa, averaged."""
    d0 = (mu_cpl(z, -1 + h, 0) - mu_cpl(z, -1 - h, 0)) / (2 * h)
    da = (mu_cpl(z, -1, +h) - mu_cpl(z, -1, -h)) / (2 * h)
    f0, fa = (d0 / SIGMA_MU) ** 2, (da / SIGMA_MU) ** 2
    return 0.5 * (f0 / f0.max() + fa / fa.max())


def v_density(z, bw=0.05, amp=30.0, scale=0.08, floor=0.05, nb=10,
              binned=True):
    """config.ScoreConfig V(z): prior-only (empty ledger).

    ``binned`` reproduces the scorer exactly (a step per Delta-z bin); the
    continuous form is the same function evaluated at z and is used for
    plotting, where the steps only add sawtooth that hides the trend.
    """
    if not binned:
        v = 1.0 / (1.0 + amp * np.exp(-np.asarray(z, dtype=float) / scale))
        top = 1.0 / (1.0 + amp * np.exp(-((nb - 0.5) * bw) / scale))
        return np.maximum(v / top, floor)
    zmid = (np.arange(nb) + 0.5) * bw
    v = 1.0 / (1.0 + amp * np.exp(-zmid / scale))
    v = np.maximum(v / v.max(), floor)
    return v[np.clip((np.asarray(z) / bw).astype(int), 0, nb - 1)]


def main(outdir="docs/analysis"):
    style = os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), "mplstyle.txt")
    if os.path.exists(style):
        plt.style.use(style)

    z = np.arange(0.02, 0.62, 0.002)
    mag = (R_AT_Z029 - mu_cpl(np.array([0.29]))[0]) + mu_cpl(z)
    F = fisher(z)
    V = v_density(z, binned=False)   # smooth, for the curves
    Vb = v_density(z)                # the scorer's actual step function

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True,
                                   gridspec_kw={"hspace": 0.08})

    ax1.plot(z, F, color="C0", label=r"$F(z)$: information per SN")
    ax1.plot(z, V, color="C1", ls="--", label=r"$V(z)$: sample-density value")
    ax1.plot(z, (lambda x: x / x.max())(F * V), color="k",
             label=r"$F\times V$: value per SN")
    ax1.set_ylabel("value per SN")
    ax1.legend(loc="upper left")
    ax1.set_ylim(0, 1.12)

    for alpha, ls, lab in ((0.4, "-", r"source limited, $\alpha=0.4$"),
                           (0.8, "--", r"background limited, $\alpha=0.8$")):
        T = 45.0 * 10 ** (alpha * (mag - 20.0)) + OVERHEAD_MIN
        rate = F * V / T
        rate /= rate.max()
        ax2.plot(z, rate, ls=ls, label=lab)
        ax2.plot(z[np.argmax(rate)], 1.0, "o", color=ax2.lines[-1].get_color(),
                 ms=5)

    for cut, col, lab in ((CUT_NOW, "C3", r"current cut $r\leq21.5$"),
                          (CUT_PROPOSED, "C2", r"proposed $r\leq22.5$")):
        zc = float(np.interp(cut, mag, z))
        for ax in (ax1, ax2):
            ax.axvline(zc, color=col, lw=1.0, alpha=0.7)
        ax2.text(zc, 1.03, lab, color=col, rotation=90, fontsize=9,
                 ha="right", va="top")

    ax2.set_ylabel("value per telescope hour")
    ax2.set_xlabel(r"redshift $z$")
    ax2.set_xlim(0.02, 0.6)
    ax2.set_ylim(0, 1.12)
    ax2.legend(loc="upper right")

    sec = ax1.secondary_xaxis("top", functions=(
        lambda zz: np.interp(zz, z, mag), lambda mm: np.interp(mm, mag, z)))
    sec.set_xlabel(r"Rubin $r$ at peak")
    sec.set_xticks([19, 20, 21, 22, 23])

    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "redshift_value.png")
    fig.savefig(out)
    print("wrote", out)

    print("\n bin        r(mid)   F(z)   V(z)   F*V   rate(0.4)  rate(0.8)")
    for i in range(10):
        m = (z >= i * 0.05) & (z < (i + 1) * 0.05)
        if not m.any():
            continue
        r4 = (F * Vb / (45.0 * 10 ** (0.4 * (mag - 20)) + OVERHEAD_MIN))
        r8 = (F * Vb / (45.0 * 10 ** (0.8 * (mag - 20)) + OVERHEAD_MIN))
        print(f"{i*0.05:.2f}-{(i+1)*0.05:.2f}   {mag[m].mean():5.2f}  "
              f"{F[m].mean():5.3f}  {Vb[m].mean():5.3f}  "
              f"{(F*Vb)[m].mean()/(F*Vb).max():5.3f}  "
              f"{r4[m].mean()/r4.max():8.3f}   {r8[m].mean()/r8.max():8.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="docs/analysis")
    main(**vars(p.parse_args()))
