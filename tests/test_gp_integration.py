"""Verify the scoring contract against the pinned robotorchan forecast API."""

import numpy as np
import pytest

from robotorchan_anomaly import (
    CausalMechanismScores,
    EventTracker,
    RankCalibrator,
    calibrated_physics_scores,
    causal_mechanism_scores,
    classification_model_scores,
    diagnose_causal_mechanisms,
    forecast_observation_scores,
    forecast_threshold_risk,
    gaussian_model_scores,
    gaussian_observation_score,
    heteroskedastic_model_scores,
    joint_gaussian_model_scores,
    nonlinear_fidelity_scores,
    physical_parameter_shift_scores,
    rank_label_requests,
    robust_model_scores,
    state_innovation_scores,
)

torch = pytest.importorskip("torch")
upstream_models = pytest.importorskip("robotorchan.models.standard.single_task")
temporal = pytest.importorskip("robotorchan.temporal")
drift = pytest.importorskip("robotorchan.temporal.drift")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_scores_match_upstream_and_preserve_dtype_and_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    y = torch.tensor([[4.0, float("nan")], [2.0, 5.0]], device=device, dtype=torch.float32)
    mean = torch.zeros_like(y)
    variance = torch.full_like(y, 0.1)
    z, nlpd = drift.predictive_residuals(y, mean, variance)
    for method, expected in [
        ("absolute_z", z.abs()),
        ("nlpd", nlpd),
        ("absolute_residual", y.abs()),
    ]:
        score = gaussian_observation_score(y, mean=mean, variance=variance, method=method)
        torch.testing.assert_close(score, expected, equal_nan=True)
    with pytest.raises(ValueError, match="floating dtype and device"):
        gaussian_observation_score(y, mean=mean.double(), variance=variance)
    with pytest.raises(ValueError, match="either all"):
        gaussian_observation_score(y, mean=mean.cpu().numpy(), variance=variance)


def test_fixed_observation_noise_added_once_in_original_units_and_calibrated():
    x = torch.linspace(0, 1, 12, dtype=torch.float64).unsqueeze(1)
    y = 10 + 7 * x
    model = upstream_models.SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 0.20))
    model.eval()
    query = x[4:8]

    with torch.no_grad():
        latent = temporal.joint_forecast(model, query)
        training_noise = temporal.joint_forecast(model, query, observation_noise=True)
        test_noise = torch.full_like(query, 0.40) / y.var(unbiased=True)
        observed = temporal.joint_forecast(model, query, observation_noise=test_noise)
        single = temporal.joint_forecast(model, query[:1], observation_noise=test_noise[:1])
    torch.testing.assert_close(
        training_noise.variance - latent.variance, torch.full_like(query, 0.20)
    )
    torch.testing.assert_close(observed.variance - latent.variance, torch.full_like(query, 0.40))
    torch.testing.assert_close(single.mean, observed.mean[:1])
    torch.testing.assert_close(single.variance, observed.variance[:1])

    values = observed.mean + torch.tensor([[3.0], [3.0], [float("nan")], [3.0]])
    scores = gaussian_observation_score(values, mean=observed.mean, variance=observed.variance)
    calibrator = RankCalibrator(alpha=0.02, score_id="gp-z", profile_id="fixture").fit(
        np.linspace(0.0, 2.0, 199)
    )
    probe = np.array([0, 1, 2, 3])
    original_reference_ranks = calibrator.p_values(probe)
    results = calibrator.detect(
        scores.squeeze(1).numpy(),
        support=["in_support", "in_support", "in_support", "out_of_support"],
        score_id="gp-z",
        profile_id="fixture",
    )
    assert results.decision.tolist() == ["alert", "alert", "abstain", "abstain"]
    assert results.reason.tolist() == ["", "", "missing_score", "out_of_support"]
    assert results.score[3] > 2.0
    np.testing.assert_array_equal(calibrator.p_values(probe), original_reference_ranks)

    tracker = EventTracker()
    updates = [
        tracker.step(str(i), decision, timestamp=float(i))
        for i, decision in enumerate(results.decision)
    ]
    assert [update.transition for update in updates] == [None, "opened", None, None]
    assert tracker.active_event == updates[1].event


def test_joint_innovation_uses_prediction_before_current_measurement():
    from robotorchan_anomaly import gaussian_innovation_scores

    times = torch.arange(3, dtype=torch.float64)
    h = times.new_tensor([[1.0], [2.0]])
    system = temporal.LinearStateSpace(times.new_tensor([[-0.1]]), times.new_ones((1, 1)), h)
    y = times.new_tensor([[0.1, 0.2], [3.0, float("nan")], [float("nan"), float("nan")]])
    noise = times.new_tensor([0.1, 0.2])
    output = temporal.multivariate_kalman_filter(system, times, y, noise)
    changed = y.clone()
    changed[1, 0] = 8.0
    counterfactual = temporal.multivariate_kalman_filter(system, times, changed, noise)
    torch.testing.assert_close(output.predicted_mean[1], counterfactual.predicted_mean[1])
    assert output.filtered_mean[1, 0] != counterfactual.filtered_mean[1, 0]

    means = output.predicted_mean @ h.T
    covariance = h @ output.predicted_covariance @ h.T + noise.diag()
    scores = gaussian_innovation_scores(
        y.numpy(), mean=means.numpy(), covariance=covariance.numpy()
    )
    assert scores.observed_count.tolist() == [2, 1, 0]
    np.testing.assert_allclose(np.nansum(scores.nlpd), -output.log_likelihood.item())
    assert np.isnan(scores.nis[-1])


@pytest.mark.parametrize("method", ["absolute_residual", "absolute_z", "nlpd"])
def test_gaussian_model_scores_match_manual_forecast(method):
    x = torch.linspace(0, 1, 20, dtype=torch.float64).unsqueeze(-1)
    y = 4 + 2 * x
    model = upstream_models.SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 0.2))
    model.eval()
    query = x[:4]
    noise = torch.full_like(query, 0.4) / y.var(unbiased=True)
    observations = y[:4].clone()
    observations[2] = float("nan")
    for observation_noise in (True, noise):
        with torch.no_grad():
            forecast = temporal.joint_forecast(
                model, query, observation_noise=observation_noise
            )
        expected = gaussian_observation_score(
            observations, mean=forecast.mean, variance=forecast.variance, method=method
        )
        actual = gaussian_model_scores(
            model, query, observations, observation_noise=observation_noise, method=method
        )
        torch.testing.assert_close(actual, expected, equal_nan=True)
        assert not actual.requires_grad


def test_gaussian_model_scores_calibrate_and_preserve_output_shape():
    x = torch.linspace(0, 1, 12, dtype=torch.float64).unsqueeze(-1)
    y = torch.cat([x, 2 * x], dim=-1)
    model = upstream_models.SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 0.1))
    model.eval()
    query = x[:3]
    with torch.no_grad():
        prediction = temporal.joint_forecast(model, query, observation_noise=True)
    observations = prediction.mean.clone()
    observations[1, 0] += 10 * prediction.variance[1, 0].sqrt()
    observations[2, 0] = float("nan")
    scores = gaussian_model_scores(model, query, observations)
    assert scores.shape == (3, 2)
    calibrator = RankCalibrator(alpha=0.05, score_id="gp", profile_id="a")
    calibrator.fit(np.linspace(0, 2, 99))
    result = calibrator.detect(scores[:, 0].cpu().numpy())
    assert result.decision.tolist() == ["normal", "alert", "abstain"]
    torch.testing.assert_close(scores[:, 1], torch.zeros_like(scores[:, 1]))


def test_gaussian_model_scores_reject_ambiguous_inputs():
    x = torch.linspace(0, 1, 12, dtype=torch.float64).unsqueeze(-1)
    model = upstream_models.SingleTaskGP(x, x, train_Yvar=torch.full_like(x, 0.1))
    model.train()
    with pytest.raises(ValueError, match="evaluation mode"):
        gaussian_model_scores(model, x, x)
    model.eval()
    with pytest.raises(ValueError, match="two-dimensional"):
        gaussian_model_scores(model, x, x.squeeze(-1))
    with pytest.raises(ValueError, match="Request observation noise"):
        gaussian_model_scores(model, x, x, observation_noise=False)
    with pytest.raises(ValueError, match="Observation noise"):
        gaussian_model_scores(model, x, x, observation_noise=-torch.ones_like(x))
    with pytest.raises(ValueError, match="same shape"):
        gaussian_model_scores(model, x, torch.cat([x, x], dim=-1))


def test_heteroskedastic_model_scores_use_original_noise_once():
    from robotorchan.models import HeteroskedasticSingleTaskGP

    grid = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
    x = grid.repeat_interleave(3, dim=0)
    noise = (0.1 + grid).repeat_interleave(3, dim=0)
    y = 5 + 3 * x + noise * x.new_tensor([-1, 0, 1]).repeat(6).unsqueeze(-1)
    model = HeteroskedasticSingleTaskGP(x, y)
    model.fit(iterations=1, optimizer_kwargs={"options": {"maxiter": 30}})
    model.eval()
    query = grid[:4]
    with torch.no_grad():
        posterior = model.posterior(query, observation_noise=False)
        noise = model.predicted_noise(query)
        observation = posterior.mean + 2 * (posterior.variance + noise).sqrt()
    observation[1] = float("nan")
    actual = heteroskedastic_model_scores(model, query, observation)
    torch.testing.assert_close(actual[[0, 2, 3]], torch.full_like(actual[[0, 2, 3]], 2))
    assert torch.isnan(actual[1]).all()
    with pytest.raises(ValueError, match="heteroskedastic_model_scores"):
        gaussian_model_scores(model, query, observation)


def test_contaminated_model_scores_integrate_latent_uncertainty():
    from robotorchan.models import ContaminatedSingleTaskGP

    x = torch.linspace(0, 1, 12, dtype=torch.float64).unsqueeze(-1)
    model = ContaminatedSingleTaskGP(x, x.sin(), num_inducing=5).to(x)
    model.fit(steps=3)
    query = x[:4]
    with torch.no_grad():
        posterior = model.posterior(query, observation_noise=False)
        y = posterior.mean + x.new_tensor([[0], [0.2], [1], [2]])
        inlier = torch.distributions.Normal(
            posterior.mean, (posterior.variance + model.inlier_scale**2).sqrt()
        )
        outlier = torch.distributions.Normal(
            posterior.mean, (posterior.variance + model.outlier_scale**2).sqrt()
        )
        pi = model.contamination_probability
        expected = -((1 - pi) * inlier.log_prob(y).exp() + pi * outlier.log_prob(y).exp()).log()
        diagnostic = model.contamination_diagnostic(query, y)
    torch.testing.assert_close(robust_model_scores(model, query, y), expected)
    torch.testing.assert_close(
        robust_model_scores(model, query, y, method="contamination_probability"), diagnostic
    )
    y[1] = float("nan")
    assert torch.isnan(robust_model_scores(model, query, y)[1]).all()
    with pytest.raises(TypeError, match="Gaussian regression"):
        gaussian_model_scores(model, query, y)


def test_student_t_model_scores_match_numerical_predictive_density():
    from robotorchan.models import StudentTSingleTaskGP
    from scipy.integrate import quad
    from scipy.stats import norm, t

    x = torch.linspace(0, 1, 12, dtype=torch.float64).unsqueeze(-1)
    model = StudentTSingleTaskGP(x, x.sin(), num_inducing=5).to(x)
    model.fit(steps=3)
    query = x[:3]
    with torch.no_grad():
        posterior = model.posterior(query, observation_noise=False)
        y = posterior.mean + x.new_tensor([[0], [0.5], [2]])
        df = model.likelihood.deg_free.item()
        scale = model.likelihood.noise.sqrt().item()
        mean = posterior.mean.squeeze(-1).tolist()
        std = posterior.variance.sqrt().squeeze(-1).tolist()
    expected = []
    for value, mu, sigma in zip(y.squeeze(-1).tolist(), mean, std, strict=True):
        density = quad(
            lambda z, value=value, mu=mu, sigma=sigma: (
                norm.pdf(z) * t.pdf(value, df, loc=mu + sigma * z, scale=scale)
            ),
            -12,
            12,
        )[0]
        expected.append(-np.log(density))
    actual = robust_model_scores(model, query, y, quadrature_points=128)
    torch.testing.assert_close(
        actual.squeeze(-1), x.new_tensor(expected), rtol=2e-3, atol=2e-3
    )
    assert not actual.requires_grad
    with pytest.raises(ValueError, match="contamination-mixture"):
        robust_model_scores(model, query, y, method="contamination_probability")
    with pytest.raises(TypeError, match="Gaussian regression"):
        gaussian_model_scores(model, query, y)


def test_joint_gaussian_scores_preserve_correlation_and_marginalize_missing():
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultitaskMultivariateNormal

    class CorrelatedModel(torch.nn.Module):
        def posterior(self, X, *, observation_noise):
            assert observation_noise is True
            return GPyTorchPosterior(
                MultitaskMultivariateNormal(
                    X.new_zeros((1, 2)), X.new_tensor([[1, 0.9], [0.9, 1]])
                )
            )

    model = CorrelatedModel().eval()
    x = torch.zeros((4, 1), dtype=torch.float64)
    y = x.new_tensor([[2, 2], [2, -2], [2, float("nan")], [float("nan")] * 2])
    result = joint_gaussian_model_scores(model, x, y)
    np.testing.assert_allclose(result.nis[:3], [8 / 1.9, 8 / 0.1, 4])
    assert result.observed_count.tolist() == [2, 2, 1, 0]
    assert np.isnan(result.nis[-1])
    assert np.isnan(result.nlpd[-1])
    expected = 0.5 * (result.nis[:2] + np.log(0.19) + 2 * np.log(2 * np.pi))
    np.testing.assert_allclose(result.nlpd[:2], expected)


def test_multitask_model_joint_scores_match_observation_posterior():
    from robotorchan.models import MultiTaskGP

    grid = torch.linspace(0, 1, 10, dtype=torch.float64).unsqueeze(-1)
    x = torch.cat([
        torch.cat([grid, torch.zeros_like(grid)], dim=-1),
        torch.cat([grid, torch.ones_like(grid)], dim=-1),
    ])
    y = torch.cat([grid.sin(), 0.1 + 1.2 * grid.sin()])
    model = MultiTaskGP(x, y, task_feature=1, output_tasks=[0, 1])
    model.eval()
    query = grid[:3] + 0.025
    observations = []
    expected_nlpd = []
    expected_z = []
    with torch.no_grad():
        for row in query:
            posterior = model.posterior(row.unsqueeze(0), observation_noise=True)
            values = posterior.mean + posterior.mean.new_tensor([[0.1, -0.2]])
            observations.append(values.squeeze(0))
            expected_nlpd.append(-posterior.distribution.log_prob(values).item())
            expected_z.append((values - posterior.mean).abs() / posterior.variance.sqrt())
    observed = torch.stack(observations)
    joint = joint_gaussian_model_scores(model, query, observed)
    np.testing.assert_allclose(joint.nlpd, expected_nlpd, rtol=1e-6, atol=1e-6)
    marginal = gaussian_model_scores(model, query, observed)
    torch.testing.assert_close(marginal, torch.cat(expected_z))
    assert joint.observed_count.tolist() == [2, 2, 2]


@pytest.mark.parametrize("family", ["pca", "pls", "random_projection", "variational"])
def test_reduced_and_variational_gp_scores_in_original_units(family):
    from robotorchan.models import PCAGP, PLSGP, RandomProjectionGP, SingleTaskVariationalGP

    generator = torch.Generator().manual_seed(78)
    x = torch.rand((32, 8), generator=generator, dtype=torch.float64)
    y = 3 + x[:, :1] * 2 - x[:, 1:2]
    if family == "pca":
        model = PCAGP(x, y, n_components=3)
    elif family == "pls":
        model = PLSGP(x, y, n_components=2)
    elif family == "random_projection":
        model = RandomProjectionGP(x, y, n_components=3)
    else:
        model = SingleTaskVariationalGP(x, y, inducing_points=6)
        model.fit(epochs=3, batch_size=16)
    model.eval()
    query = torch.rand((20, 8), generator=generator, dtype=x.dtype)
    with torch.no_grad():
        posterior = model.posterior(query, observation_noise=True)
        std = posterior.variance.sqrt()
        observations = posterior.mean + 0.5 * std
    scores = gaussian_model_scores(model, query, observations)
    torch.testing.assert_close(scores, torch.full_like(scores, 0.5))
    reference = RankCalibrator(alpha=0.1, score_id=family, profile_id="normal")
    reference.fit(scores[:, 0].numpy())
    fault = observations[:2] + 5 * std[:2]
    result = reference.detect(gaussian_model_scores(model, query[:2], fault)[:, 0].numpy())
    assert result.decision.tolist() == ["alert", "alert"]


@pytest.mark.parametrize("family", ["binary", "multiclass", "ordinal"])
def test_classification_model_scores_match_native_class_probabilities(family):
    from robotorchan.models.classification import (
        BinarySingleTaskGPClassifier,
        MulticlassSingleTaskGPClassifier,
        OrdinalSingleTaskGPClassifier,
    )

    torch.manual_seed(123)
    x = torch.linspace(0, 1, 18, dtype=torch.float64).unsqueeze(-1)
    if family == "binary":
        labels = (x[:, 0] > 0.5).long()
        model = BinarySingleTaskGPClassifier(x, labels, inducing_points=6)
        faults = (1,)
        kwargs = {}
    else:
        labels = (x[:, 0] * 3).long().clamp_max(2)
        constructor = (
            MulticlassSingleTaskGPClassifier
            if family == "multiclass"
            else OrdinalSingleTaskGPClassifier
        )
        model = constructor(x, labels, num_classes=3, inducing_points=6)
        faults = (1, 2)
        kwargs = {"num_samples": 64} if family == "multiclass" else {}
    model.fit(epochs=3)
    model.eval()
    query = x[::4]
    with torch.no_grad():
        torch.manual_seed(42)
        probability = model.predict_proba(query, **kwargs)
    torch.manual_seed(42)
    scores = classification_model_scores(model, query, anomaly_labels=faults, **kwargs)
    torch.testing.assert_close(scores, probability[:, list(faults)].sum(-1))
    weights = {label: float(label * 2) for label in faults}
    torch.manual_seed(42)
    severity = classification_model_scores(
        model, query, anomaly_labels=faults, severity_weights=weights, **kwargs
    )
    expected = (probability[:, list(faults)] * x.new_tensor(list(weights.values()))).sum(-1)
    torch.testing.assert_close(severity, expected)
    assert scores.shape == (len(query),)
    assert scores.device == probability.device and scores.dtype == probability.dtype
    assert not scores.requires_grad


def test_classification_scores_use_explicit_labels_and_calibrate_without_relabeling():
    class FaultModel(torch.nn.Module):
        class_labels = ("severe", "normal", "mild")
        num_classes = 3

        def predict_proba(self, X, **kwargs):
            return X

    model = FaultModel().eval()
    normal = torch.tensor([[0.01, 0.97, 0.02]] * 99, dtype=torch.float64)
    faults = ("mild", "severe")
    scores = classification_model_scores(model, normal, anomaly_labels=faults)
    reference = RankCalibrator(alpha=0.05, score_id="fault-probability", profile_id="a")
    reference.fit(scores.numpy())
    query = torch.tensor([[0.01, 0.97, 0.02], [0.6, 0.1, 0.3]], dtype=normal.dtype)
    scores = classification_model_scores(model, query, anomaly_labels=faults)
    torch.testing.assert_close(scores, query.new_tensor([0.03, 0.9]))
    result = reference.detect(scores.numpy())
    assert result.decision.tolist() == ["normal", "alert"]
    severity = classification_model_scores(
        model, query, anomaly_labels=faults, severity_weights={"mild": 1, "severe": 4}
    )
    torch.testing.assert_close(severity, query.new_tensor([0.06, 2.7]))
    single = classification_model_scores(model, query[:1], anomaly_labels=faults)
    assert single.shape == (1,)


def test_classification_scores_reject_invalid_probabilities_and_labels():
    class FaultModel(torch.nn.Module):
        class_labels = (0, 1)
        num_classes = 2

        def predict_proba(self, X):
            return X

    model = FaultModel().eval()
    x = torch.tensor([[0.1, 0.9]])
    for labels in ((), (1, 1), (0, 1), (2,)):
        with pytest.raises(ValueError, match="fault labels"):
            classification_model_scores(model, x, anomaly_labels=labels)
    with pytest.raises(ValueError, match="exactly the fault labels"):
        classification_model_scores(model, x, anomaly_labels=(1,), severity_weights={0: 2})
    with pytest.raises(ValueError, match="strictly positive"):
        classification_model_scores(model, x, anomaly_labels=(1,), severity_weights={1: -1})
    for invalid in (x * 0.5, x * 2, -x, torch.full_like(x, float("nan"))):
        with pytest.raises(ValueError):
            classification_model_scores(model, invalid, anomaly_labels=(1,))
    model.train()
    with pytest.raises(ValueError, match="evaluation mode"):
        classification_model_scores(model, x, anomaly_labels=(1,))


def test_rank_label_requests_filters_and_preserves_native_utility():
    from robotorchan_anomaly import ObservationCandidate, rank_observations

    calls = []

    def acquisition(X):
        calls.append(X.clone())
        return X[:, 0, 0]

    x = torch.tensor([[0.4], [0.9], [0.8], [0.7], [0.0], [0.5]])
    ids = ["a", "pending", "costly", "late", "zero", "b"]
    costs = [1, 1, 4, 1, 1, 2]
    delays = [0, 0, 0, 5, 0, 1]
    result = rank_label_requests(
        acquisition, x, request_ids=ids, costs=costs, delays=delays,
        budget=2, max_delay=1, pending_ids=["pending"],
    )
    expected = rank_observations(
        [ObservationCandidate(i, float(s), c, d) for i, s, c, d in zip(
            ids, x[:, 0], costs, delays, strict=True
        )],
        budget=2, max_delay=1, pending_ids=["pending"],
    )
    assert result == expected
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], x[[0, 4, 5]].unsqueeze(-2))
    assert rank_label_requests(
        acquisition, x, request_ids=ids, costs=costs, delays=delays,
        budget=0, max_delay=1,
    ) == []
    assert len(calls) == 1


def test_rank_label_requests_validates_metadata_and_utility():
    x = torch.ones((2, 1))
    kwargs = dict(request_ids=["a", "b"], costs=[1, 1], delays=[0, 0], budget=2, max_delay=1)
    with pytest.raises(ValueError, match="align"):
        rank_label_requests(lambda X: X[:, 0, 0], x[:1], **kwargs)
    with pytest.raises(ValueError, match="one utility"):
        rank_label_requests(lambda X: X, x, **kwargs)
    with pytest.raises(ValueError, match="nonnegative"):
        rank_label_requests(lambda X: -X[:, 0, 0], x, **kwargs)
    with pytest.raises(ValueError, match="unique"):
        rank_label_requests(
            lambda X: X[:, 0, 0], x, **(kwargs | {"request_ids": ["a", "a"]})
        )


def test_normal_reference_features_and_native_active_label_loop():
    from robotorchan.acquisition import BALD, PredictiveEntropy
    from robotorchan.models.classification import BinarySingleTaskGPClassifier

    from robotorchan_anomaly import MADDetector, ObservationCandidate, rank_observations

    torch.manual_seed(12)
    # Train a normal-only feature scorer on separate reference rows.
    reference = np.linspace(-0.3, 0.3, 31).reshape(-1, 1)
    detector = MADDetector().fit(reference)
    raw = np.array([-0.25, 0.1, 0.2, 0.8, 1.1, 1.4, 0.05, 0.6]).reshape(-1, 1)
    features = torch.tensor(
        np.column_stack([raw[:, 0], detector.score_samples(raw)]), dtype=torch.float64
    )
    # Only these labels are initially available to the classifier.
    labelled = [0, 3]
    labels = torch.tensor([0, 1], dtype=torch.long)
    pool = [1, 2, 4, 5, 6, 7]
    model = BinarySingleTaskGPClassifier(features[labelled], labels, inducing_points=2)
    model.fit(epochs=3)
    model.eval()
    ids = [str(i) for i in pool]
    costs = [1, 2, 1, 1, 1, 2]
    delays = [0] * len(pool)
    for acquisition in (BALD(model), PredictiveEntropy(model)):
        with torch.no_grad():
            utility = acquisition(features[pool].unsqueeze(-2))
        expected = rank_observations(
            [ObservationCandidate(i, float(s), c, d) for i, s, c, d in zip(
                ids, utility, costs, delays, strict=True
            )],
            budget=2, max_delay=1,
        )
        requests = rank_label_requests(
            acquisition, features[pool], request_ids=ids, costs=costs,
            delays=delays, budget=2, max_delay=1,
        )
        assert [r.request_id for r in requests] == [r.request_id for r in expected]
        np.testing.assert_allclose([r.score for r in requests], [r.score for r in expected])
    assert requests
    selected = int(requests[0].request_id)
    # Simulate one external inspection, not a pseudo-label from the score.
    confirmed_label = int(raw[selected, 0] > 0.5)
    updated = BinarySingleTaskGPClassifier(
        features[[*labelled, selected]],
        torch.cat([labels, labels.new_tensor([confirmed_label])]),
        inducing_points=3,
    )
    updated.fit(epochs=3)
    updated.eval()
    remaining = [i for i in pool if i != selected]
    scores = classification_model_scores(updated, features[remaining], anomaly_labels=(1,))
    assert scores.shape == (len(remaining),)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_calibrated_physics_scores_include_parameter_and_observation_uncertainty():
    from robotorchan.physics import GaussianCalibration, fit_calibration_map

    x = torch.linspace(0.1, 1, 8, dtype=torch.float64).unsqueeze(-1)
    y = 2 * x[:, 0]

    def physical(inputs, theta):
        return theta[0] * inputs[:, 0]

    def kernel(left, right, theta):
        return 0.01 * (-(left - right.mT).square()).exp()

    calibration = GaussianCalibration(
        x, y, physical, kernel, 0.02, lambda theta: -theta.square().sum() / 20
    )
    fit = fit_calibration_map(calibration, x.new_ones(1))
    samples = fit.mode + x.new_tensor([[-0.2], [0.0], [0.2]])
    query = x.new_tensor([[0.15], [0.45], [0.85]])
    noise = x.new_tensor([[0.03], [0.04], [0.05]])
    with torch.no_grad():
        predictions = [calibration.conditional_prediction(query, theta) for theta in samples]
        means = torch.stack([p.mean for p in predictions])
        mean = means.mean(dim=0).unsqueeze(-1)
        conditional = torch.stack([p.variance for p in predictions]).mean(dim=0)
        parameter = means.var(dim=0, unbiased=False)
        variance = (conditional + parameter).unsqueeze(-1) + noise
        observations = mean + 3 * variance.sqrt()
    observations[1] = float("nan")
    result = calibrated_physics_scores(
        calibration, samples, query, observations, observation_variance=noise
    )
    torch.testing.assert_close(result[[0, 2]], torch.full_like(result[[0, 2]], 3))
    assert torch.isnan(result[1]).all()
    assert parameter.max() > 0
    actual = calibrated_physics_scores(
        calibration, samples, query, observations, observation_variance=noise, method="nlpd"
    )
    expected = gaussian_observation_score(
        observations, mean=mean, variance=variance, method="nlpd"
    )
    torch.testing.assert_close(actual, expected, equal_nan=True)
    assert not actual.requires_grad
    with pytest.raises(ValueError, match="positive"):
        calibrated_physics_scores(
            calibration, samples, query, observations, observation_variance=-1
        )


def test_physical_parameter_shift_matches_independent_gaussian_difference():
    from torch.distributions import MultivariateNormal

    mean = torch.tensor([1., 2.], dtype=torch.float64)
    cov = mean.new_tensor([[0.2, 0.1], [0.1, 0.3]])
    reference = MultivariateNormal(mean, cov)
    current = MultivariateNormal(mean + mean.new_tensor([0.5, -0.5]), cov * 2)
    result = physical_parameter_shift_scores(reference, current)
    delta = current.mean - reference.mean
    total = reference.covariance_matrix + current.covariance_matrix
    np.testing.assert_allclose(result.delta, delta.numpy())
    np.testing.assert_allclose(result.absolute_z, (delta.abs() / total.diag().sqrt()).numpy())
    np.testing.assert_allclose(result.nis, (delta @ torch.linalg.solve(total, delta)).item())
    assert physical_parameter_shift_scores(reference, reference).nis == 0
    with pytest.raises(ValueError, match="unbatched"):
        physical_parameter_shift_scores(reference, current.expand((2,)))


def test_native_physical_calibration_detects_shift_in_identifiable_parameters():
    from robotorchan.physics import (
        GaussianCalibration,
        calibration_identifiability,
        calibration_laplace,
        fit_calibration_map,
    )

    x = torch.linspace(-1, 1, 12, dtype=torch.float64).unsqueeze(-1)
    true = x.new_tensor([2.0, 1.0])

    def physical(inputs, theta):
        return theta[0] * inputs[:, 0] + theta[1]

    def kernel(left, right, theta):
        return 0.005 * (-(left - right.mT).square()).exp()

    def posterior(observed):
        calibration = GaussianCalibration(
            x, observed, physical, kernel, 0.01, lambda t: -t.square().sum() / 20
        )
        mode = fit_calibration_map(calibration, x.new_zeros(2)).mode
        return calibration_laplace(calibration, mode)

    assert calibration_identifiability(lambda t: physical(x, t), true).rank == 2
    reference = posterior(physical(x, true))
    healthy = posterior(physical(x, true + x.new_tensor([0.01, 0.01])))
    fault = posterior(physical(x, true + x.new_tensor([1.0, 0.0])))
    healthy_shift = physical_parameter_shift_scores(reference, healthy)
    fault_shift = physical_parameter_shift_scores(reference, fault)
    assert fault_shift.nis > healthy_shift.nis
    assert fault_shift.absolute_z[0] > 3
    assert fault_shift.absolute_z[0] > fault_shift.absolute_z[1]
    assert fault_shift.delta[0] > 0


def test_causal_mechanism_scores_native_scm_and_propagation():
    from robotorchan.causal import CausalGraph, CausalObservation, GPStructuralCausalModel

    names = ("load", "pressure", "flow")
    x = np.linspace(0.05, 0.95, 16)
    records = [
        CausalObservation(dict(zip(names, map(float, (v, v, 0.1 + 0.8 * v)), strict=True)))
        for v in x
    ]
    graph = CausalGraph.from_edges([("load", "pressure"), ("pressure", "flow")], nodes=names)
    model = GPStructuralCausalModel(graph, records)
    model.fit(optimizer_kwargs={"options": {"maxiter": 15}})
    with torch.no_grad():
        # The downstream measurement follows its mechanism at the changed parent.
        load = torch.tensor([[0.3]], dtype=model.dtype)
        pressure = torch.tensor([[0.8]], dtype=model.dtype)
        downstream = model.mechanism_posterior("flow", pressure, observation_noise=True)
        upstream = model.mechanism_posterior("pressure", load, observation_noise=True)
        flow = downstream.mean.item()
        expected = abs(pressure.item() - upstream.mean.item()) / upstream.variance.sqrt().item()
    rows = np.array([
        [0.3, 0.8, flow],
        [0.3, np.nan, flow],
        [0.3, 1.5, flow],
    ])
    result = causal_mechanism_scores(model, rows, columns=names)
    assert result.nodes == ("pressure", "flow")
    np.testing.assert_allclose(result.score[0], [expected, 0.0], atol=1e-6)
    assert result.status[1].tolist() == ["missing_node_or_parent"] * 2
    assert result.status[2].tolist() == ["scored", "parent_out_of_range"]
    assert np.isnan(result.score[2, 1])
    reordered = causal_mechanism_scores(model, rows[:, [2, 0, 1]], columns=(
        "flow", "load", "pressure"
    ))
    np.testing.assert_allclose(reordered.score, result.score)
    omitted = causal_mechanism_scores(model, rows[:, [0, 2]], columns=("load", "flow"))
    assert np.isnan(omitted.score).all()
    with pytest.raises(ValueError, match="non-root"):
        causal_mechanism_scores(model, rows, columns=names, nodes=("load",))


def test_causal_diagnosis_bonferroni_and_abstention():
    nodes = ("pressure", "flow", "quality")
    normal = np.column_stack([
        np.linspace(0, 1, 99),
        np.linspace(0, 1, 99),
        np.r_[0.5, np.full(98, np.nan)],
    ])
    status = np.where(np.isfinite(normal), "scored", "missing_node_or_parent")
    reference = CausalMechanismScores(nodes, normal, status)
    observed = np.array([[4., 0.1, 9.], [np.nan, 5., np.nan], [0.97, 0.1, np.nan]])
    eval_status = np.array([
        ["scored", "scored", "scored"],
        ["parent_out_of_range", "scored", "missing_node_or_parent"],
        ["scored", "scored", "missing_node_or_parent"],
    ])
    evaluation = CausalMechanismScores(nodes, observed, eval_status)
    result = diagnose_causal_mechanisms(reference, evaluation, alpha=0.05)
    assert result.hypotheses == (("pressure",), ("flow",), ())
    assert result.decision[0].tolist() == ["alert", "normal", "abstain"]
    assert result.reason[0, 2] == "insufficient_calibration"
    assert result.reason[1, 0] == "parent_out_of_range"
    assert result.decision[2, 0] == "normal"  # p=0.04 exceeds 0.05/3
    assert np.isnan(result.p_value[1, 0])
    np.testing.assert_allclose(result.p_value[0, 0], 0.01)
    with pytest.raises(ValueError, match="ordered nodes"):
        diagnose_causal_mechanisms(reference, CausalMechanismScores(
            nodes[::-1], observed, eval_status
        ))


def test_forecast_scores_align_rolling_horizons_and_missing_observations():
    times = torch.arange(8, dtype=torch.float64)
    values = times[:, None].clone()
    values[5] = float("nan")
    model = upstream_models.SingleTaskGP(
        times[:3, None] / 8, values[:3], train_Yvar=torch.full_like(values[:3], 0.1)
    )
    model.eval()

    def predictor(past_times, past_values, future_times):
        assert past_times[-1] < future_times[0]
        return temporal.joint_forecast(model, future_times[:, None] / 8, observation_noise=True)

    with torch.no_grad():
        rolling = temporal.rolling_forecast_backtest(
            times, values, origins=[2, 4], horizons=2, predictor=predictor
        )
    result = forecast_observation_scores(rolling.forecast, rolling.targets)
    expected = (rolling.targets - rolling.forecast.mean).abs() / rolling.forecast.variance.sqrt()
    torch.testing.assert_close(result, expected, equal_nan=True)
    assert result.shape == (2, 2, 1)
    assert torch.isnan(result[1, 0, 0])


def test_state_innovation_adapter_matches_native_filter_likelihood_and_missing():
    times = torch.arange(4, dtype=torch.float64)
    h = times.new_tensor([[1.0], [2.0]])
    system = temporal.LinearStateSpace(times.new_tensor([[-0.1]]), times.new_ones((1, 1)), h)
    observations = times.new_tensor([
        [0.2, 0.4], [1.0, float("nan")], [float("nan"), float("nan")], [0.2, 0.3]
    ])
    noise = times.new_tensor([[0.2, 0.02], [0.02, 0.3]])
    diagonal = times.new_tensor([0.1, 0.1])
    result = temporal.multivariate_kalman_filter(
        system, times, observations, diagonal, noise_covariance=noise - diagonal.diag()
    )
    scores = state_innovation_scores(
        result, observations, observation_matrix=h, observation_covariance=noise
    )
    np.testing.assert_allclose(np.nansum(scores.nlpd), -result.log_likelihood.item())
    assert scores.observed_count.tolist() == [2, 1, 0, 2]
    assert np.isnan(scores.nis[2])
    changed = observations.clone()
    changed[1, 0] = 8
    counterfactual = temporal.multivariate_kalman_filter(
        system, times, changed, diagonal, noise_covariance=noise - diagonal.diag()
    )
    torch.testing.assert_close(result.predicted_mean[1], counterfactual.predicted_mean[1])
    assert result.filtered_mean[1, 0] != counterfactual.filtered_mean[1, 0]
    offset = times.new_tensor([0.4, -0.2])
    shifted = state_innovation_scores(
        result, observations + offset, observation_matrix=h.expand(4, 2, 1),
        observation_covariance=noise.expand(4, 2, 2), observation_offset=offset,
    )
    np.testing.assert_allclose(shifted.nis, scores.nis, equal_nan=True)


def test_threshold_crossing_preserves_path_dependence_and_censoring():
    samples = torch.tensor([
        [[0., 0.], [2., 0.], [0., 0.]],
        [[0., -2.], [0., 0.], [3., 0.]],
        [[0., 0.], [0., 0.], [0., 0.]],
        [[0., 0.], [2., 0.], [2., 0.]],
    ], dtype=torch.float64)
    forecast = temporal.ForecastResult(samples.mean(0), samples.var(0), samples)
    risk = forecast_threshold_risk(forecast, lower=-2., upper=2.)
    torch.testing.assert_close(risk.first_crossing_probability, samples.new_tensor([.25, .5, 0]))
    torch.testing.assert_close(risk.cumulative_probability, samples.new_tensor([.25, .75, .75]))
    torch.testing.assert_close(risk.no_crossing_probability, samples.new_tensor(.25))
    torch.testing.assert_close(
        risk.marginal_probability, samples.new_tensor([[0., .25], [.5, 0.], [.5, 0.]])
    )
    with pytest.raises(ValueError, match="trajectory samples"):
        forecast_threshold_risk(temporal.ForecastResult(forecast.mean, forecast.variance), upper=1)
    with pytest.raises(ValueError, match="strictly below"):
        forecast_threshold_risk(forecast, lower=2., upper=1.)


def test_threshold_risk_uses_native_joint_gp_trajectories():
    torch.manual_seed(9)
    x = torch.linspace(0, 0.8, 12, dtype=torch.float64).unsqueeze(-1)
    model = upstream_models.SingleTaskGP(x, x, train_Yvar=torch.full_like(x, 0.01))
    model.eval()
    query = x.new_tensor([[0.85], [0.9], [0.95], [1.0]])
    with torch.no_grad():
        forecast = temporal.joint_forecast(model, query, num_samples=64)
    risk = forecast_threshold_risk(forecast, upper=0.95)
    expected = (forecast.samples[:, :, 0] >= 0.95).to(torch.int64).cummax(dim=1).values
    torch.testing.assert_close(risk.cumulative_probability, expected.to(x.dtype).mean(0))
    torch.testing.assert_close(
        risk.first_crossing_probability.sum() + risk.no_crossing_probability, x.new_tensor(1.)
    )


def test_standard_multifidelity_simulator_and_real_observations():
    from robotorchan.models import SingleTaskMultiFidelityGP
    from robotorchan.physics import SimulatorAdapter

    simulator = SimulatorAdapter(lambda row: 0.6 * row[0] + 0.2)
    design = torch.linspace(0.05, 0.95, 12, dtype=torch.float64).unsqueeze(-1)
    low = simulator.evaluate(design)
    real_x = design[::3]
    real_y = 0.8 * real_x + 0.1
    train_x = torch.cat([
        torch.cat([design, torch.zeros_like(design)], dim=-1),
        torch.cat([real_x, torch.ones_like(real_x)], dim=-1),
    ])
    train_y = torch.cat([low, real_y])
    model = SingleTaskMultiFidelityGP(
        train_x, train_y, train_Yvar=torch.full_like(train_y, 0.01),
        data_fidelities=[1],
    )
    model.eval()
    query = design[1::3]
    target = torch.cat([query, torch.ones_like(query)], dim=-1)
    with torch.no_grad():
        posterior = model.posterior(target, observation_noise=True)
        observed = posterior.mean + 3 * posterior.variance.sqrt()
    scores = gaussian_model_scores(model, target, observed)
    torch.testing.assert_close(scores, torch.full_like(scores, 3))
    reference = RankCalibrator(alpha=0.05, score_id="mf-z", profile_id="real")
    reference.fit(np.linspace(0, 2, 99))
    assert reference.detect(scores[:, 0].numpy()).decision.tolist() == ["alert"] * len(query)


def test_nonlinear_fidelity_scores_match_native_draws_and_mixture_density():
    from robotorchan.physics import NonlinearFidelityPredictor, nonlinear_fidelity_training_inputs

    x = torch.linspace(0.1, 0.9, 8, dtype=torch.float64).unsqueeze(-1)
    low = upstream_models.SingleTaskGP(
        x, x, train_Yvar=torch.full_like(x, 0.02), outcome_transform=None
    )
    high = upstream_models.SingleTaskGP(
        nonlinear_fidelity_training_inputs(x, lambda u: u),
        x.square(), train_Yvar=torch.full_like(x, 0.01), outcome_transform=None,
    )
    predictor = NonlinearFidelityPredictor([low, high]).eval()
    query = x[1::2]
    noise = query.new_tensor([[0.02], [0.03], [0.04], [0.05]])
    base = torch.randn(
        (2, 64, len(query)), dtype=x.dtype, generator=torch.Generator().manual_seed(7)
    )
    with torch.no_grad():
        draws = predictor.sample_paths(query, num_samples=64, base_samples=base)
        mean = draws.mean(0)
        variance = draws.var(0, unbiased=False) + noise
        y = mean + 2 * variance.sqrt()
        density = torch.distributions.Normal(draws, noise.sqrt()).log_prob(y).exp().mean(0)
        expected_nlpd = -density.log()
    y[1] = float("nan")
    expected_nlpd[1] = float("nan")
    kwargs = dict(observation_variance=noise, num_samples=64, base_samples=base)
    actual = nonlinear_fidelity_scores(predictor, query, y, **kwargs)
    torch.testing.assert_close(actual, expected_nlpd, equal_nan=True)
    z = nonlinear_fidelity_scores(predictor, query, y, method="absolute_z", **kwargs)
    expected_z = torch.full_like(z, 2)
    expected_z[1] = float("nan")
    torch.testing.assert_close(z, expected_z, equal_nan=True)
    assert not actual.requires_grad
    low_score = nonlinear_fidelity_scores(
        predictor, query, y, target_level=0, observation_variance=noise,
        num_samples=64, base_samples=base[:1],
    )
    assert not torch.allclose(low_score[0], actual[0])
    with pytest.raises(ValueError, match="positive"):
        nonlinear_fidelity_scores(predictor, query, y, observation_variance=0)
    with pytest.raises(ValueError, match="Target level"):
        nonlinear_fidelity_scores(predictor, query, y, observation_variance=0.1, target_level=2)
