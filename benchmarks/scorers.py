"""Benchmark adapters around public estimators and scoring functions."""

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from robotorchan_anomaly import MADDetector, gaussian_observation_score, pca_scores

SYNTHETIC_METHODS = ("mad", "isolation_forest", "pca_spe", "pca_t2", "ridge")
GP_METHODS = ("gp_absolute_z", "gp_nlpd", "physics_gp_absolute_z", "biased_physics_gp_absolute_z")
SECOM_METHODS = SYNTHETIC_METHODS[:4]
SECOM_GP_METHODS = (
    "conditional_ridge", "conditional_gp_z", "conditional_gp_nlpd",
    "multi_sensor_ridge", "multi_sensor_gp_z", "multi_sensor_gp_rms",
    "multi_sensor_multitask_nis", "multi_sensor_gp_nis_matched",
    "multi_sensor_pls_gp_z",
)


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


def secom_conditional_scorer(method, train, seed):
    """Predict a training-selected sensor from other sensors, without target leakage."""
    if method.startswith("multi_sensor_"):
        return secom_multi_sensor_scorer(method, train, seed)
    # Choose the most observed nonconstant sensor; ties follow column order.
    counts = np.isfinite(train).sum(axis=0)
    eligible = [
        i for i in range(train.shape[1])
        if counts[i] >= 40 and np.std(train[np.isfinite(train[:, i]), i]) > 0
    ]
    if len(eligible) < 2:
        raise ValueError("Need two sufficiently observed variable sensors.")
    target = max(eligible, key=lambda i: counts[i])
    columns = [i for i in eligible if i != target]
    inputs = train[:, columns]
    medians = np.nanmedian(inputs, axis=0)

    def fill(x):
        selected = x[:, columns]
        return np.where(np.isnan(selected), medians, selected)

    observed = np.isfinite(train[:, target]) & np.isfinite(inputs).any(axis=1)
    scaler = StandardScaler().fit(fill(train)[observed])
    reducer = PCA(n_components=min(8, len(columns), int(observed.sum()) - 1), svd_solver="full")
    features = reducer.fit_transform(scaler.transform(fill(train)[observed]))
    response = train[observed, target]
    if method == "conditional_ridge":
        model = Ridge(alpha=1.0).fit(features, response)

        def score(x, y):
            return np.abs(y - model.predict(x))
    else:
        import torch
        from robotorchan.models import SingleTaskGP

        from robotorchan_anomaly import gaussian_model_scores

        torch.manual_seed(seed)
        model = SingleTaskGP(torch.from_numpy(features), torch.from_numpy(response[:, None]))
        model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
        model.eval()

        def score(x, y):
            with torch.no_grad():
                return gaussian_model_scores(
                    model, torch.from_numpy(x), torch.from_numpy(y[:, None]),
                    method="nlpd" if method == "conditional_gp_nlpd" else "absolute_z",
                )[:, 0].numpy()

    def predict(x):
        valid = np.isfinite(x[:, target]) & np.isfinite(x[:, columns]).any(axis=1)
        result = np.full(len(x), np.nan)
        if valid.any():
            result[valid] = score(
                reducer.transform(scaler.transform(fill(x)[valid])), x[valid, target]
            )
        return result

    return predict


def secom_multi_sensor_scorer(method, train, seed):
    """Monitor four distinct targets with training-only residual scaling."""
    counts = np.isfinite(train).sum(axis=0)
    eligible = [
        i for i in range(train.shape[1])
        if counts[i] >= 40 and np.std(train[np.isfinite(train[:, i]), i]) > 0
    ]
    if len(eligible) < 5:
        raise ValueError("Need at least five eligible sensors.")
    targets = sorted(eligible, key=lambda i: (-counts[i], i))[:4]
    columns = [i for i in eligible if i not in targets]
    medians = np.nanmedian(train[:, columns], axis=0)

    def fill(x):
        selected = x[:, columns]
        return np.where(np.isnan(selected), medians, selected)

    valid = np.isfinite(train[:, targets]).all(axis=1)
    valid &= np.isfinite(train[:, columns]).any(axis=1)
    scaler = StandardScaler().fit(fill(train)[valid])
    reducer = PCA(n_components=min(8, len(columns), int(valid.sum()) - 1), svd_solver="full")
    response = train[valid][:, targets]
    standardized = scaler.transform(fill(train)[valid])
    if method == "multi_sensor_pls_gp_z":
        reducer = PLSRegression(n_components=min(8, len(columns), len(response) - 1))
        reducer.fit(standardized, response)
        features = reducer.transform(standardized)
    else:
        features = reducer.fit_transform(standardized)
    scale = response.std(axis=0)
    scale = np.where(scale > 0, scale, 1)
    if method == "multi_sensor_multitask_nis":
        import torch
        from robotorchan.models import MultiTaskGP

        from robotorchan_anomaly import joint_gaussian_model_scores

        torch.manual_seed(seed)
        # Bound exact joint training cost; deterministic training-only subsample.
        indices = np.linspace(0, len(features) - 1, min(96, len(features)), dtype=int)
        x = torch.from_numpy(features[indices])
        y = torch.from_numpy(response[indices])
        long_x = torch.cat([
            torch.cat((x, x.new_full((len(x), 1), task)), dim=1)
            for task in range(len(targets))
        ])
        model = MultiTaskGP(
            long_x, y.T.reshape(-1, 1), task_feature=x.shape[1],
            output_tasks=list(range(len(targets))),
        )
        model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
        model.eval()

        def score(x, y):
            return joint_gaussian_model_scores(
                model, torch.from_numpy(x), torch.from_numpy(y)
            ).nis[:, None]
    elif method == "multi_sensor_ridge":
        model = Ridge(alpha=1.0).fit(features, response)

        def score(x, y):
            return np.abs(y - model.predict(x)) / scale
    else:
        import torch
        from robotorchan.models import SingleTaskGP

        from robotorchan_anomaly import gaussian_model_scores

        torch.manual_seed(seed)
        if method == "multi_sensor_gp_nis_matched":
            indices = np.linspace(0, len(features) - 1, min(96, len(features)), dtype=int)
            model = SingleTaskGP(
                torch.from_numpy(features[indices]), torch.from_numpy(response[indices])
            )
        else:
            model = SingleTaskGP(torch.from_numpy(features), torch.from_numpy(response))
        model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
        model.eval()

        def score(x, y):
            with torch.no_grad():
                return gaussian_model_scores(
                    model, torch.from_numpy(x), torch.from_numpy(y)
                ).numpy()

    def predict(x):
        valid = np.isfinite(x[:, targets]).all(axis=1)
        valid &= np.isfinite(x[:, columns]).any(axis=1)
        result = np.full(len(x), np.nan)
        if valid.any():
            values = score(
                reducer.transform(scaler.transform(fill(x)[valid])), x[valid][:, targets]
            )
            if method == "multi_sensor_gp_nis_matched":
                result[valid] = np.sum(values**2, axis=1)
            elif method == "multi_sensor_gp_rms":
                result[valid] = np.sqrt(np.mean(values**2, axis=1))
            else:
                result[valid] = np.max(values, axis=1)
        return result

    return predict


SECOM_SUPERVISED_METHODS = (
    "supervised_logistic", "supervised_gp", "hybrid_logistic", "hybrid_gp",
    "hybrid_residual_logistic", "hybrid_residual_gp",
    "few_label_random_gp", "few_label_bald_gp",
)


def secom_supervised_scorer(method, train, labels, seed):
    """Use only the chronological fitting partition's product labels."""
    # Reserve an earlier normal-only reference for hybrid features.
    # Use the same later labelled partition for both matched classifier variants.
    split = len(train) // 2
    reference = train[:split][~labels[:split]]
    train, labels = train[split:], labels[split:]
    hybrid = method.startswith("hybrid_")
    anomaly_scorers = (
        [secom_scorer(name, reference, seed) for name in ("mad", "pca_spe", "pca_t2")]
        if hybrid else []
    )
    if method.startswith("hybrid_residual_"):
        anomaly_scorers.append(secom_multi_sensor_scorer("multi_sensor_gp_rms", reference, seed))
    present = np.isfinite(train).any(axis=0)
    medians = np.nanmedian(train[:, present], axis=0)

    def fill(x):
        selected = x[:, present]
        return np.where(np.isnan(selected), medians, selected)

    valid = np.isfinite(train[:, present]).any(axis=1)
    scaler = StandardScaler().fit(fill(train)[valid])
    reducer = PCA(n_components=min(16, present.sum(), valid.sum() - 1), svd_solver="full")
    features = reducer.fit_transform(scaler.transform(fill(train)[valid]))
    def augment(features, rows):
        if not hybrid:
            return features
        scores = np.column_stack([scorer(rows) for scorer in anomaly_scorers])
        return np.column_stack((features, np.log1p(np.maximum(scores, 0))))

    features = augment(features, train[valid])
    feature_scaler = StandardScaler().fit(features[np.isfinite(features).all(axis=1)])
    usable = np.isfinite(features).all(axis=1)
    features = feature_scaler.transform(features[usable])
    labels = labels[valid][usable].astype(int)
    if method.endswith("logistic"):
        model = LogisticRegression(max_iter=500, random_state=seed).fit(features, labels)

        def score(x):
            return model.predict_proba(x)[:, 1]
    else:
        import torch
        from robotorchan.models.classification import BinarySingleTaskGPClassifier

        from robotorchan_anomaly import classification_model_scores

        torch.manual_seed(seed)
        x = torch.from_numpy(features)
        y = torch.from_numpy(labels)

        def fit_classifier(indices):
            model = BinarySingleTaskGPClassifier(
                x[indices], y[indices], inducing_points=min(32, len(indices))
            )
            model.fit(epochs=100)
            model.eval()
            return model

        if method.startswith("few_label_"):
            from robotorchan.acquisition import BALD

            from robotorchan_anomaly import rank_label_requests

            rng = np.random.default_rng(seed)
            order = rng.permutation(len(x)).tolist()
            selected = order[:16]
            remaining = order[16:]
            # No class-stratified seed: only queried labels may be inspected.
            while len(selected) < min(48, len(x)):
                if method == "few_label_bald_gp" and len(np.unique(labels[selected])) == 2:
                    model = fit_classifier(selected)
                    ranked = rank_label_requests(
                        BALD(model), x[remaining], request_ids=[str(i) for i in remaining],
                        costs=[1.0] * len(remaining), delays=[0.0] * len(remaining),
                        budget=1.0, max_delay=0.0,
                    )
                    chosen = int(ranked[0].request_id) if ranked else remaining[0]
                else:
                    chosen = remaining[0]
                selected.append(chosen)
                remaining.remove(chosen)
            if len(np.unique(labels[selected])) < 2:
                probability = float(np.mean(labels[selected]))

                def score(x):
                    return np.full(len(x), probability)
            else:
                model = fit_classifier(selected)
        else:
            model = fit_classifier(list(range(len(x))))

        if not method.startswith("few_label_") or len(np.unique(labels[selected])) == 2:

            def score(x):
                return classification_model_scores(
                    model, torch.from_numpy(x), anomaly_labels=(1,)
                ).numpy()

    def predict(x):
        valid = np.isfinite(x[:, present]).any(axis=1)
        result = np.full(len(x), np.nan)
        if valid.any():
            features = augment(reducer.transform(scaler.transform(fill(x)[valid])), x[valid])
            usable = np.isfinite(features).all(axis=1)
            if usable.any():
                result[np.flatnonzero(valid)[usable]] = score(
                    feature_scaler.transform(features[usable])
                )
        return result

    return predict
