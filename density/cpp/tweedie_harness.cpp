// Evaluates the Tweedie log density and its first derivatives wrt log(phi), p and eta = log(mu) with the
// code of include/GPBoost/tweedie_utils.h of one GPBoost version, as the likelihood code of that version
// combines it with the location-dependent part. Compiled once per version (see build.sh):
//   TW_VERSION = 0: GPBoost 1.8.0 (canonical form, the index of the largest term is limited to 1e6)
//   TW_VERSION = 1: after PR #188 (canonical form, at most 1e6 terms around the largest one)
//   TW_VERSION = 2: after commit f5fccf9 (dispersion-model form with centred terms, as #188 otherwise)
// The saddlepoint approximation (tw_saddle) uses the deviance term of version 2.
#include <GPBoost/tweedie_utils.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>

using namespace GPBoost;

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

inline void EvaluateOne(double y, double mu, double rho, double p, bool derivs, TweedieSpecialFunctionCache* cache,
	double* logf, double* d_rho, double* d_p, double* d_eta, int64_t* n_terms) {
	const double eta = std::log(mu);
	const TweedieDerivativeOrder order = derivs ? TweedieDerivativeOrder::kFirst : TweedieDerivativeOrder::kValue;
#if TW_VERSION < 2
	const auto res = EvaluateTweedieLogNormalizer(y, rho, p, 1., 0., order, derivs, 1000000, cache);
#else
	const auto res = EvaluateTweedieLogNormalizer(y, rho, p, 1., order, derivs, 1000000, cache);
#endif
	*n_terms = (y > 0. && res.converged) ? res.upper - res.lower + 1 : 0;
	if (!res.converged) {
		*logf = *d_rho = *d_p = *d_eta = kNaN;
		return;
	}
	const double log_scaled_a = TweedieLogScaledA(eta, rho, p);
	const double log_scaled_b = TweedieLogScaledB(y, eta, rho, p);
#if TW_VERSION < 2
	// likelihoods.h and likelihoods_aux_pars.h of GPBoost 1.8.0
	const double canonical = TweedieLocationQuantityFromLogScaled(TweedieLocationQuantity::kCanonical, log_scaled_a, log_scaled_b, p);
	*logf = res.log_a + canonical;
	if (!derivs) return;
	*d_rho = res.d_rho - canonical;
	const double coefficient_a = eta / (2. - p) - 1. / ((2. - p) * (2. - p));
	const double coefficient_b = eta / (p - 1.) + 1. / ((p - 1.) * (p - 1.));
	*d_p = res.d_theta + TweedieSignedLogSum(coefficient_a, log_scaled_a, coefficient_b, log_scaled_b);
#else
	const auto deviance_term = EvaluateTweedieDevianceTerm(y, eta, rho, p, derivs);
	*logf = res.log_a + deviance_term.value;
	if (!derivs) return;
	*d_rho = res.d_rho - deviance_term.value;
	*d_p = res.d_theta + deviance_term.d_p;
#endif
	*d_eta = TweedieLocationQuantityFromLogScaled(TweedieLocationQuantity::kScore, log_scaled_a, log_scaled_b, p);
}

}  // namespace

extern "C" {

// Log density (and derivatives if derivs != 0) at n points with a common phi and p; returns the
// time of the loop in seconds, repeated 'reps' times
double tw_eval(int n, const double* y, const double* mu, double phi, double p, int derivs, int reps,
	double* logf, double* d_rho, double* d_p, double* d_eta, int64_t* n_terms) {
	TweedieSpecialFunctionCache cache;
	const double rho = std::log(phi);
	const auto start = std::chrono::steady_clock::now();
	for (int r = 0; r < reps; ++r) {
		for (int i = 0; i < n; ++i) {
			EvaluateOne(y[i], mu[i], rho, p, derivs != 0, &cache, logf + i, d_rho + i, d_p + i, d_eta + i, n_terms + i);
		}
	}
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

#if TW_VERSION == 2
// Saddlepoint approximation -log(2 pi phi y^p) / 2 - d(y, mu) / (2 phi), with the deviance term of GPBoost
double tw_saddle(int n, const double* y, const double* mu, double phi, double p, int derivs, int reps,
	double* logf, double* d_rho, double* d_p, double* d_eta) {
	const double rho = std::log(phi);
	const auto start = std::chrono::steady_clock::now();
	for (int r = 0; r < reps; ++r) {
		for (int i = 0; i < n; ++i) {
			const double eta = std::log(mu[i]);
			const auto dev = EvaluateTweedieDevianceTerm(y[i], eta, rho, p, derivs != 0);
			if (y[i] == 0.) {
				logf[i] = dev.value;
				if (derivs) { d_rho[i] = -dev.value; d_p[i] = dev.d_p; }
			}
			else {
				const double log_y = std::log(y[i]);
				logf[i] = -0.5 * (std::log(2. * M_PI) + rho + p * log_y) + dev.value;
				if (derivs) { d_rho[i] = -0.5 - dev.value; d_p[i] = -0.5 * log_y + dev.d_p; }
			}
			if (derivs) d_eta[i] = EvaluateTweedieLocationQuantity(TweedieLocationQuantity::kScore, y[i], eta, rho, p);
		}
	}
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
#endif

}  // extern "C"
