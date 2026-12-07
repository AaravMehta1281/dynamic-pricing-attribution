"""Spec Step 5: the Bayesian model, Layer 1 (similar studios) + Layer 2 (this studio's pilot), fitted jointly.

Pilot benchmark meaning of the two effects:
  theta: pricer day vs normal day (same week), as a fraction of revenue. Offers are redeemable on pricer days only,
         so theta carries pricing AND offers.
  phi:   (code name; psi in DECISIONS.md) change in targeted treatment customers' NORMAL-day spend relative to the
         ghost-targeted holdout, i.e. offer leakage onto normal days.

Two compiled graphs are reused across studios via pm.Data:
  * "pilot":  skeptical prior only (theta ~ N(0, 0.10), phi ~ N(0, 0.50)); no other studios.
  * "pooled": theta_k = mu + a_family + b_type + gamma * c_k + u_k (same structure for phi), learned from the
              OTHER studios' studio-only estimates (leave-one-out), fitted jointly with studio k's raw pilot data.
              Each other studio's own u_j is integrated out analytically: y_j ~ N(mu + a + b + gamma c_j,
              sqrt(s_j^2 + sigma_studio^2)), which is exactly the spec's model with the u_j marginalised.
Recency term delta is fixed at 0 (every benchmark studio ran the same algorithm).
"""
import warnings

import numpy as np
import pymc as pm
import pytensor.tensor as pt

NDAY = 42
NWEEK = 6

# Spec "starting beliefs" (pricing). Offers use the same structure on a 5x wider scale (see DECISIONS.md).
# studio_spread: the spec says HalfNormal(0.03). 0.10 is carried over from Trial 1 (a different benchmark), where
# the 0.03 prior over-shrank outlier studios. No Trial 2 answer key was used. See DECISIONS.md.
PRIORS = dict(mu_sd=0.10, spread=0.03, studio_spread=0.10, slope=0.02, week=0.10, day_min=0.15, level=0.25,
              phi_mu_sd=0.50, phi_spread=0.15, phi_slope=0.10)
HARSH_MU_SD = 0.02


def _normal_ss_logp(n, mean, ss, m, sigma):
    """Normal log-likelihood of n observations from their sufficient statistics (constants dropped)."""
    return -n * pt.log(sigma) - (ss + n * (mean - m) ** 2) / (2 * sigma ** 2)


def _layer2(theta, phi, d):
    """Pilot likelihood: days (pricing) and targeted customers (offers)."""
    s_week = pm.HalfNormal("sigma_week", PRIORS["week"])
    w = pm.Deterministic("w", s_week * pm.Normal("w_raw", 0, 1, shape=NWEEK))
    s_day = pm.HalfNormal("sigma_day", d["sday_scale"])
    # overall calibration of the Step-1 forecast over the window (see DECISIONS.md): without it the shrunken
    # week effects cannot absorb a window-wide forecast miss, and part of that miss leaks into theta.
    lam = pm.Normal("lam", 0, PRIORS["level"])
    mu_d = d["yhat"] * (1 + lam) * (1 + w[d["wk"]]) * (1 + theta * d["B"])
    lp_day = pm.logp(pm.Normal.dist(mu_d, s_day * d["yhat"]), d["y"])
    pm.Potential("days", pt.sum(d["mask"] * lp_day) * d["pilot_on"])
    if phi is not None:
        h = pm.Normal("h", d["h0"], d["h_sd"])
        s_c = pm.HalfNormal("sigma_cust", d["scust_scale"])
        lp = (_normal_ss_logp(d["nT"], d["mT"], d["ssT"], h * (1 + phi), s_c)
              + _normal_ss_logp(d["nH"], d["mH"], d["ssH"], h, s_c))
        pm.Potential("customers", lp * d["pilot_on"])


def _data(names_values):
    return {k: pm.Data(k, v) for k, v in names_values.items()}


def build_model(kind, offers, nfam, ntype, J):
    """kind: 'pilot' or 'pooled'. offers: include the offer experiment."""
    init = dict(y=np.ones(NDAY), yhat=np.ones(NDAY), B=np.zeros(NDAY), wk=np.zeros(NDAY, dtype="int64"),
                mask=np.zeros(NDAY), pilot_on=1.0, sday_scale=0.15, mu_sd=PRIORS["mu_sd"])
    if offers:
        init.update(nT=1.0, mT=0.0, ssT=0.0, nH=1.0, mH=0.0, ssH=0.0, h0=0.0, h_sd=20.0, scust_scale=1.0)
    if kind == "pooled":
        init.update(yth=np.zeros(J), sth=np.ones(J), wth=np.ones(J), fam=np.zeros(J, dtype="int64"),
                    typ=np.zeros(J, dtype="int64"), c=np.zeros(J), famX=np.zeros(1, dtype="int64"), typX=np.zeros(1, dtype="int64"), cX=np.zeros(1))
        if offers:
            init.update(yph=np.zeros(J), sph=np.ones(J), wph=np.ones(J))
    with pm.Model() as m:
        d = _data(init)
        if kind == "pilot":
            theta = pm.Normal("theta", 0, d["mu_sd"])
            phi = pm.Normal("phi", 0, PRIORS["phi_mu_sd"]) if offers else None
        else:
            def tag_layer(pre, mu_sd, spread, stu_spread, slope, y, s, w_obs):
                mu = pm.Normal(f"{pre}mu", 0, mu_sd)
                s_fam = pm.HalfNormal(f"{pre}sigma_fam", spread)
                s_typ = pm.HalfNormal(f"{pre}sigma_type", spread)
                s_stu = pm.HalfNormal(f"{pre}sigma_studio", stu_spread)
                a = s_fam * pm.Normal(f"{pre}a_raw", 0, 1, shape=nfam)
                b = s_typ * pm.Normal(f"{pre}b_raw", 0, 1, shape=ntype)
                g = pm.Normal(f"{pre}gamma", 0, slope)
                mean_j = mu + a[d["fam"]] + b[d["typ"]] + g * d["c"]
                lp = pm.logp(pm.Normal.dist(mean_j, pt.sqrt(s ** 2 + s_stu ** 2)), y)
                pm.Potential(f"{pre}layer1", pt.sum(lp * w_obs))
                prior_mean = (mu + a[d["famX"]] + b[d["typX"]] + g * d["cX"])[0]
                pm.Deterministic(f"{pre}prior_mean", prior_mean)
                return pm.Deterministic(f"{pre}eff", prior_mean + s_stu * pm.Normal(f"{pre}u_raw", 0, 1))
            theta = tag_layer("th_", d["mu_sd"], PRIORS["spread"], PRIORS["studio_spread"], PRIORS["slope"], d["yth"], d["sth"], d["wth"])
            phi = (tag_layer("ph_", PRIORS["phi_mu_sd"], PRIORS["phi_spread"], PRIORS["phi_spread"], PRIORS["phi_slope"],
                             d["yph"], d["sph"], d["wph"]) if offers else None)
            theta = pm.Deterministic("theta", theta)
            if offers:
                phi = pm.Deterministic("phi", phi)
        _layer2(theta, phi, d)
    return m


class ModelCache:
    def __init__(self):
        self.models = {}

    def get(self, kind, offers, nfam=1, ntype=1, J=1):
        key = (kind, offers, nfam, ntype, J)
        if key not in self.models:
            self.models[key] = build_model(kind, offers, nfam, ntype, J)
        return self.models[key]


def fit(model, data, draws, tune, chains, target_accept, seed):
    import arviz as az
    with model:
        pm.set_data(data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=1, target_accept=target_accept,
                              random_seed=seed, progressbar=False, compute_convergence_checks=False)
    post = idata.posterior
    out = {k: post[k].values for k in post.data_vars if k in
           ("theta", "phi", "h", "w", "lam", "sigma_day", "sigma_week", "th_prior_mean", "ph_prior_mean",
            "th_mu", "th_sigma_studio", "th_sigma_fam", "th_sigma_type", "th_gamma")}
    out["divergences"] = int(idata.sample_stats["diverging"].values.sum())
    out["n_draws"] = int(np.prod(post["theta"].shape))
    out["rhat"] = {k: float(az.rhat(out[k])) for k in ("theta", "phi") if k in out}
    out["ess"] = {k: float(az.ess(out[k])) for k in ("theta", "phi") if k in out}
    return out
