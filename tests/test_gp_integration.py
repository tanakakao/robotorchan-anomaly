"""Verify the scoring contract against the pinned robotorchan forecast API."""

import numpy as np
import pytest

from robotorchan_anomaly import (
    EventTracker,
    RankCalibrator,
    gaussian_model_scores,
    gaussian_observation_score,
    heteroskedastic_model_scores,
    robust_model_scores,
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
