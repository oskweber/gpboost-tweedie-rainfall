"""Three ways to evaluate the Tweedie (compound Poisson-Gamma, 1 < p < 2) log density.

* series: the series of Dunn and Smyth (2005), ported line by line from GPBoost 1.8.0
  (include/GPBoost/tweedie_utils.h, EvaluateTweedieLogNormalizer, and the location part of
  likelihoods.h). Terms within eps^2 of the largest term are summed; more than 10^6 terms is a
  failure (NaN), as in GPBoost.
* fourier: inversion of the characteristic function of the continuous part (Dunn and Smyth, 2008),
  with QUADPACK's QAWF routine for Fourier integrals on [0, inf) (scipy.integrate.quad).
* saddle: the saddlepoint approximation (Nelder and Pregibon, 1987), which is not normalised.

All three give the exact point mass P(Y = 0) = exp(-mu^(2-p) / (phi (2-p))).
The reference is the same series summed in 40-digit arithmetic with mpmath until the omitted terms
are below 10^-40 of the sum.
"""
import math

import mpmath
import numpy as np
from numba import njit, cfunc, types, carray
from scipy import LowLevelCallable
from scipy.integrate import quad

MAX_TERMS = 1_000_000
LOG_TOL = 2.0 * math.log(np.finfo(float).eps)


@njit(cache=True)
def _series_log_term(j, log_y, rho, p):
    alpha = (2.0 - p) / (p - 1.0)
    return (j * alpha * (log_y - math.log(p - 1.0)) - j * (alpha + 1.0) * rho
            - j * math.log(2.0 - p) - math.lgamma(j + 1.0) - math.lgamma(j * alpha))


@njit(cache=True)
def _series_one(y, mu, phi, p):
    """Returns (log density, number of terms summed); NaN if the series does not converge."""
    log_mu = math.log(mu)
    rho = math.log(phi)
    if y == 0.0:
        return -math.exp((2.0 - p) * log_mu) / (phi * (2.0 - p)), 0
    log_y = math.log(y)
    log_mode = (2.0 - p) * log_y - rho - math.log(2.0 - p)
    if log_mode > math.log(MAX_TERMS):
        return np.nan, 0
    mode = max(1, int(math.floor(math.exp(log_mode))))
    mode_term = _series_log_term(mode, log_y, rho, p)
    while mode < MAX_TERMS:
        nxt = _series_log_term(mode + 1, log_y, rho, p)
        if nxt <= mode_term:
            break
        mode_term = nxt
        mode += 1
    while mode > 1:
        prv = _series_log_term(mode - 1, log_y, rho, p)
        if prv <= mode_term:
            break
        mode_term = prv
        mode -= 1
    lower = mode
    while lower > 1 and _series_log_term(lower - 1, log_y, rho, p) - mode_term > LOG_TOL:
        lower -= 1
    upper = mode
    while upper < MAX_TERMS and _series_log_term(upper + 1, log_y, rho, p) - mode_term > LOG_TOL:
        upper += 1
    if upper == MAX_TERMS or upper - lower + 1 > MAX_TERMS:
        return np.nan, upper - lower + 1
    max_log = -np.inf
    for j in range(lower, upper + 1):
        max_log = max(max_log, _series_log_term(j, log_y, rho, p))
    s = 0.0
    for j in range(lower, upper + 1):
        s += math.exp(_series_log_term(j, log_y, rho, p) - max_log)
    log_a = max_log + math.log(s) - log_y
    # Location-dependent part of the canonical form, as in GPBoost 1.8.0
    loc = (y * math.exp((1.0 - p) * log_mu) / (1.0 - p) - math.exp((2.0 - p) * log_mu) / (2.0 - p)) / phi
    return log_a + loc, upper - lower + 1


@njit(cache=True)
def series_logpdf(y, mu, phi, p):
    out = np.empty(y.shape[0])
    for i in range(y.shape[0]):
        out[i] = _series_one(y[i], mu[i], phi, p)[0]
    return out


@njit(cache=True)
def series_terms(y, mu, phi, p):
    out = np.empty(y.shape[0], dtype=np.int64)
    for i in range(y.shape[0]):
        out[i] = _series_one(y[i], mu[i], phi, p)[1]
    return out


@njit(cache=True)
def saddle_logpdf(y, mu, phi, p):
    out = np.empty(y.shape[0])
    for i in range(y.shape[0]):
        m = mu[i]
        if y[i] == 0.0:
            out[i] = -m ** (2.0 - p) / (phi * (2.0 - p))
            continue
        yi = y[i]
        dev = 2.0 * (yi ** (2.0 - p) / ((1.0 - p) * (2.0 - p)) - yi * m ** (1.0 - p) / (1.0 - p)
                     + m ** (2.0 - p) / (2.0 - p))
        out[i] = -0.5 * math.log(2.0 * math.pi * phi * yi ** p) - dev / (2.0 * phi)
    return out


# Fourier inversion. With lam = mu^(2-p) / (phi (2-p)), alpha = (2-p) / (p-1) and
# gam = phi (p-1) mu^(p-1), the characteristic function is
#   E exp(itY) = exp(lam ((1 - i gam t)^(-alpha) - 1)),
# and the density of the continuous part is (1 / (pi gam)) int_0^inf Re[g(s) exp(-i s y / gam)] ds with
# g(s) = E exp(i s Y / gam) - exp(-lam). Re[g e^{-isx}] = Re g cos(sx) + Im g sin(sx).
@cfunc(types.double(types.intc, types.CPointer(types.double)))
def _fourier_integrand(n, xx):
    a = carray(xx, (n,))
    s, lam, alpha, part = a[0], a[1], a[2], a[3]
    r = math.exp(-0.5 * alpha * math.log1p(s * s))
    th = alpha * math.atan(s)
    mod = math.exp(lam * (r * math.cos(th) - 1.0))
    if part == 0.0:
        return mod * math.cos(lam * r * math.sin(th)) - math.exp(-lam)
    return mod * math.sin(lam * r * math.sin(th))


_INTEGRAND = LowLevelCallable(_fourier_integrand.ctypes)


def fourier_logpdf(y, mu, phi, p, rel_tol=1e-10):
    out = np.empty(len(y))
    approx = np.exp(saddle_logpdf(y, mu, phi, p))
    for i, (yi, m) in enumerate(zip(y, mu)):
        lam = m ** (2 - p) / (phi * (2 - p))
        if yi == 0:
            out[i] = -lam
            continue
        alpha = (2 - p) / (p - 1)
        gam = phi * (p - 1) * m ** (p - 1)
        x = yi / gam
        tol = rel_tol * approx[i] * gam * math.pi
        c, _ = quad(_INTEGRAND, 0, np.inf, args=(lam, alpha, 0.0), weight="cos", wvar=x,
                    epsabs=tol, limlst=200, limit=200)
        s, _ = quad(_INTEGRAND, 0, np.inf, args=(lam, alpha, 1.0), weight="sin", wvar=x,
                    epsabs=tol, limlst=200, limit=200)
        val = (c + s) / (math.pi * gam)
        out[i] = math.log(val) if np.isfinite(val) and val > 0 else np.nan  # failure
    return out


def reference_logpdf(y, mu, phi, p, dps=40):
    """Series of Dunn and Smyth summed in high precision: the exact log density."""
    with mpmath.workdps(dps):
        p_, phi_, y_, mu_ = mpmath.mpf(p), mpmath.mpf(phi), mpmath.mpf(y), mpmath.mpf(mu)
        lam = mu_ ** (2 - p_) / (phi_ * (2 - p_))
        if y == 0:
            return float(-lam)
        alpha = (2 - p_) / (p_ - 1)
        log_y, rho = mpmath.log(y_), mpmath.log(phi_)

        def term(j):
            return (j * alpha * (log_y - mpmath.log(p_ - 1)) - j * (alpha + 1) * rho
                    - j * mpmath.log(2 - p_) - mpmath.loggamma(j + 1) - mpmath.loggamma(j * alpha))

        mode = max(1, int(mpmath.floor(mpmath.exp((2 - p_) * log_y - rho - mpmath.log(2 - p_)))))
        while term(mode + 1) > term(mode):
            mode += 1
        while mode > 1 and term(mode - 1) > term(mode):
            mode -= 1
        top = term(mode)
        cut = top - dps * mpmath.log(10) - 10
        total = mpmath.mpf(0)
        j = mode
        while True:
            t = term(j)
            total += mpmath.exp(t - top)
            if t < cut:
                break
            j += 1
        j = mode - 1
        while j >= 1:
            t = term(j)
            total += mpmath.exp(t - top)
            if t < cut:
                break
            j -= 1
        log_a = top + mpmath.log(total) - log_y
        loc = (y_ * mu_ ** (1 - p_) / (1 - p_) - mu_ ** (2 - p_) / (2 - p_)) / phi_
        return float(log_a + loc)


METHODS = {"series": series_logpdf, "fourier": fourier_logpdf, "saddle": saddle_logpdf}


def simulate(rng, mu, phi, p):
    lam = mu ** (2 - p) / (phi * (2 - p))
    n = rng.poisson(lam)
    shape = n * (2 - p) / (p - 1)
    scale = phi * (p - 1) * mu ** (p - 1)
    y = np.zeros_like(mu, dtype=float)
    wet = n > 0
    y[wet] = rng.gamma(shape[wet], scale[wet] if np.ndim(scale) else scale)
    return y
