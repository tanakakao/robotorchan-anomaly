"""Benchmark adapters around public estimators and scoring functions."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from robotorchan_anomaly import MADDetector, gaussian_observation_score, pca_scores

SYNTHETIC_METHODS = ("mad", "isolation_forest", "pca_spe", "pca_t2", "ridge")
GP_METHODS = ("gp_absolute_z", "gp_nlpd", "physics_gp_absolute_z", "biased_physics_gp_absolute_z")
SECOM_METHODS = SYNTHETIC_METHODS[:4]


def classical(method, train, seed):
    if method == "mad":
        model = MADDetector().fit(train)
        return model.score_samples
    scaler = StandardScaler().fit(train)
    z = scaler.transform(train)
    if method == "isolation_forest":
        model = IsolationForest(n_estimators=96, n_jobs=1, random_state=seed).fit(z)
        return lambda x: -model.score_samples(scaler.transform(x))
    model = PCA(n_components=min(8, z.shape[1] - 1), svd_solver="full").fit(z)
    output = 1 if method == "pca_spe" else 0
    return lambda x: pca_scores(model, scaler.transform(x))[output]


def synthetic_scorer(method, x_train, y_train, seed):
    if method in GP_METHODS:
        return gp_scorer(method, x_train, y_train, seed)
    if method == "ridge":
        model = make_pipeline(PolynomialFeatures(degree=2), Ridge(alpha=0.05))
        model.fit(x_train, y_train)
        return lambda x, y: np.abs(y - model.predict(x))
    score = classical(method, np.column_stack((x_train, y_train)), seed)

    def predict(x, y):
        observed = np.isfinite(y)
        result = np.full(len(y), np.nan)
        if observed.any():
            result[observed] = score(np.column_stack((x[observed], y[observed])))
        return result

    return predict


def gp_scorer(method, x_train, y_train, seed):
    import torch
    from robotorchan.models.standard.single_task import SingleTaskGP
    from robotorchan.physics import PhysicsMean
    from robotorchan.temporal import joint_forecast

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y = torch.from_numpy(x_train), torch.from_numpy(y_train[:, None])
    options = {}
    if method in ("physics_gp_absolute_z", "biased_physics_gp_absolute_z"):

        def physical_mean(z):
            return 0.40 + 2.15 * z[..., 0] ** 2 + 0.50 * z[..., 1]

        options = dict(mean_module=PhysicsMean(physical_mean), outcome_transform=None)
    model = SingleTaskGP(x, y, **options)
    model.fit(optimizer_kwargs={"options": {"maxiter": 60}})
    model.eval()

    @torch.no_grad()
    def predict(query, observed):
        forecast = joint_forecast(model, torch.from_numpy(query), observation_noise=True)
        mean = forecast.mean
        if method == "biased_physics_gp_absolute_z":
            # The stress test changes the mean only outside the training speed range.
            mean = mean + 5 * (torch.from_numpy(query[:, :1]) - 0.75).clamp_min(0)
        return gaussian_observation_score(
            torch.from_numpy(observed[:, None]),
            mean=mean,
            variance=forecast.variance,
            method="nlpd" if method == "gp_nlpd" else "absolute_z",
        )[:, 0].numpy()

    return predict


def secom_scorer(method, train, seed):
    present = np.isfinite(train).any(axis=0)
    reference = train[:, present]
    median = np.nanmedian(reference, axis=0)
    # Select and impute using accepted training products only.
    filled = np.where(np.isnan(reference), median, reference)
    variable = np.var(filled, axis=0) > 0
    score = classical(method, filled[:, variable], seed)

    def predict(x):
        selected = x[:, present][:, variable]
        result = np.full(len(selected), np.nan)
        observed = np.isfinite(selected).any(axis=1)
        if observed.any():
            rows = selected[observed]
            result[observed] = score(np.where(np.isnan(rows), median[variable], rows))
        return result

    return predict
