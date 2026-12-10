"""The Tweedie log density and its first derivatives with three versions of GPBoost's series, the saddlepoint
approximation, Fourier inversion, and a reference in 192-bit interval arithmetic.

* old  (GPBoost 1.8.0): canonical form; fails when the index of the largest term exceeds 10^6.
* pr188 (PR #188): canonical form; at most 10^6 terms around the largest term, wherever it is.
* new  (commit f5fccf9, current master): as pr188, in the dispersion-model form with centred terms.
* saddle: saddlepoint approximation, with the deviance term of the new version.
* fourier: Fourier inversion of tweedie_density.py; derivatives by central differences.

The three series and the saddlepoint approximation run the C++ code of GPBoost through the harness in cpp/
(build it with cpp/build.sh). The derivatives are wrt rho = log(phi) and p, at fixed mu.
"""
import ctypes
import math
from pathlib import Path

import numpy as np
from flint import arb, ctx

import tweedie_density as td

_DIR = Path(__file__).resolve().parent / "cpp"
_LIBS = {"old": "v180", "pr188": "v188", "new": "vf5fccf9"}
_dbl = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")


def _load(tag):
    lib = ctypes.CDLL(str(_DIR / f"libtweedie_{tag}.so"))
    lib.tw_eval.restype = ctypes.c_double
    lib.tw_eval.argtypes = [ctypes.c_int, _dbl, _dbl, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                            _dbl, _dbl, _dbl, _dbl, _i64]
    if tag == "vf5fccf9":
        lib.tw_saddle.restype = ctypes.c_double
        lib.tw_saddle.argtypes = [ctypes.c_int, _dbl, _dbl, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                  ctypes.c_int, _dbl, _dbl, _dbl, _dbl]
    return lib


_LOADED = {name: _load(tag) for name, tag in _LIBS.items()}
SERIES = tuple(_LIBS)
METHODS = SERIES + ("saddle", "fourier")


def evaluate(method, y, mu, phi, p, derivs=True, reps=1):
    """Returns dict(logf, d_rho, d_p, terms, seconds), seconds = time per evaluation."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    mu = np.ascontiguousarray(mu, dtype=np.float64)
    n = len(y)
    out = {k: np.full(n, np.nan) for k in ("logf", "d_rho", "d_p", "d_eta")}
    terms = np.zeros(n, dtype=np.int64)
    if method in SERIES:
        sec = _LOADED[method].tw_eval(n, y, mu, phi, p, int(derivs), reps, out["logf"], out["d_rho"], out["d_p"],
                                      out["d_eta"], terms)
    elif method == "saddle":
        sec = _LOADED["new"].tw_saddle(n, y, mu, phi, p, int(derivs), reps, out["logf"], out["d_rho"], out["d_p"],
                                       out["d_eta"])
    else:
        return fourier(y, mu, phi, p, derivs)
    out["terms"] = terms
    out["seconds"] = sec / reps / n
    return out


def fourier(y, mu, phi, p, derivs=True, h=1e-4):
    """Fourier inversion; derivatives by central differences with step h in log(phi) and in p."""
    import time
    start = time.perf_counter()
    logf = td.fourier_logpdf(y, mu, phi, p)
    sec = (time.perf_counter() - start) / len(y)
    out = dict(logf=logf, terms=np.zeros(len(y), dtype=np.int64), seconds=sec)
    if derivs:
        out["d_rho"] = (td.fourier_logpdf(y, mu, phi * math.exp(h), p)
                        - td.fourier_logpdf(y, mu, phi * math.exp(-h), p)) / (2 * h)
        hp = min(h, 0.5 * (p - 1), 0.5 * (2 - p))
        out["d_p"] = (td.fourier_logpdf(y, mu, phi, p + hp) - td.fourier_logpdf(y, mu, phi, p - hp)) / (2 * hp)
    else:
        out["d_rho"] = out["d_p"] = np.full(len(y), np.nan)
    return out


def reference(y, mu, phi, p, prec=192, cut=100.0):
    """log f and its derivatives wrt log(phi) and p, from the series of Dunn and Smyth (2005) in the canonical form,
    summed in 'prec'-bit interval arithmetic over all terms within exp(-cut) of the largest one. The inputs are taken
    as the exact binary values of the doubles."""
    old_prec = ctx.prec
    ctx.prec = prec
    try:
        y_, mu_, phi_, p_ = arb(float(y)), arb(float(mu)), arb(float(phi)), arb(float(p))
        rho = phi_.log()
        log_mu = mu_.log()
        # Location part (y mu^(1-p) / (1-p) - mu^(2-p) / (2-p)) / phi and its derivatives
        a = (log_mu * (2 - p_)).exp()
        b = y_ * (log_mu * (1 - p_)).exp()
        loc = (b / (1 - p_) - a / (2 - p_)) / phi_
        dloc_p = (b * (1 / (1 - p_) ** 2 - log_mu / (1 - p_)) - a * (1 / (2 - p_) ** 2 - log_mu / (2 - p_))) / phi_
        if y == 0:
            return float(loc.mid()), float(-loc.mid()), float(dloc_p.mid())
        log_y = y_.log()
        alpha = (2 - p_) / (p_ - 1)
        alpha_p = -1 / (p_ - 1) ** 2
        c1 = log_y - (p_ - 1).log()
        c2 = (2 - p_).log()

        def term(j, lgf):
            ja = alpha * j
            t = ja * c1 - j * rho / (p_ - 1) - j * c2 - lgf - ja.lgamma()
            dt = j * (alpha_p * (c1 - rho - ja.digamma()) - alpha / (p_ - 1) + 1 / (2 - p_))
            return t, dt

        j0 = math.exp((2 - p) * math.log(y) - math.log(phi) - math.log(2 - p))
        mode = max(1, int(j0))
        lgf_mode = arb(mode + 1).lgamma()
        tm, _ = term(mode, lgf_mode)
        # climb to the discrete maximum
        while True:
            tn, _ = term(mode + 1, lgf_mode + arb(mode + 1).log())
            if tn > tm:
                mode, lgf_mode, tm = mode + 1, lgf_mode + arb(mode + 1).log(), tn
                continue
            if mode > 1:
                tp, _ = term(mode - 1, lgf_mode - arb(mode).log())
                if tp > tm:
                    mode, lgf_mode, tm = mode - 1, lgf_mode - arb(mode).log(), tp
                    continue
            break
        top = tm
        s0, s_rho, s_p = arb(0), arb(0), arb(0)
        top_f = float(top.mid())
        for direction in (1, -1):
            j = mode if direction == 1 else mode - 1
            lgf = lgf_mode if direction == 1 else lgf_mode - arb(mode).log()
            while j >= 1:
                t, dt = term(j, lgf)
                w = (t - top).exp()
                s0 += w
                s_rho += w * j
                s_p += w * dt
                if float(t.mid()) < top_f - cut:
                    break
                if direction == 1:
                    j += 1
                    lgf += arb(j).log()
                else:
                    lgf -= arb(j).log()
                    j -= 1
        logf = top + s0.log() - log_y + loc
        d_rho = -s_rho / s0 / (p_ - 1) - loc
        d_p = s_p / s0 + dloc_p
        for v in (logf, d_rho, d_p):
            if v.rad() > 1e-25 * max(1.0, abs(float(v.mid()))):
                raise RuntimeError(f"reference not accurate: {v}")
        return float(logf.mid()), float(d_rho.mid()), float(d_p.mid())
    finally:
        ctx.prec = old_prec
