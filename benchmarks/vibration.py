"""Evaluate measured vibration recordings without overlapping recording splits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import hilbert, welch
from sklearn.metrics import average_precision_score

from robotorchan_anomaly import RankCalibrator

from .scorers import classical, secom_conditional_scorer


def waveform_features(wave, sample_rate, window=2048):
    wave = np.asarray(wave, dtype=float)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Expected a finite one-dimensional recording.")
    if sample_rate <= 0 or window < 32 or len(wave) < window:
        raise ValueError("Invalid sampling rate or window.")
    blocks = wave[:len(wave) // window * window].reshape(-1, window)
    frequency, power = welch(blocks, fs=sample_rate, nperseg=min(512, window), axis=1)
    bands = [
        power[:, (frequency >= a) & (frequency < b)].sum(axis=1)
        for a, b in zip(np.linspace(0, sample_rate / 2, 9)[:-1],
                        np.linspace(0, sample_rate / 2, 9)[1:], strict=True)
    ]
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    peak = np.max(np.abs(blocks), axis=1)
    return np.column_stack((rms, peak, *bands))


def bearing_features(wave, sample_rate, rpm, window=2048):
    """Envelope spectral energy near nominal bearing orders and harmonics."""
    base = waveform_features(wave, sample_rate, window)
    blocks = np.asarray(wave, dtype=float)[:len(base) * window].reshape(-1, window)
    envelope = np.abs(hilbert(blocks, axis=1))
    frequency, power = welch(
        envelope, fs=sample_rate, nperseg=window, axis=1
    )
    resolution = sample_rate / window
    bands = []
    for order in (3.5848, 5.4152, 4.7135):
        for harmonic in (1, 2, 3):
            center = rpm / 60 * order * harmonic
            mask = np.abs(frequency - center) <= max(resolution, 0.05 * center)
            bands.append(power[:, mask].sum(axis=1) * resolution)
    return np.column_stack((base, *bands))


def load_conditioned_scorer(
    train, loads, *, joint=False, matched=False, heteroskedastic=False, physics=False,
    multifidelity=False
):
    """Predict log vibration features from load using native GPs."""
    import torch
    from robotorchan.models import HeteroskedasticSingleTaskGP, MultiTaskGP, SingleTaskGP

    from robotorchan_anomaly import (
        gaussian_model_scores,
        heteroskedastic_model_scores,
        joint_gaussian_model_scores,
    )

    x = torch.as_tensor(loads[:, None] / 3.0, dtype=torch.double)
    y = torch.as_tensor(np.log1p(train), dtype=torch.double)
    torch.manual_seed(13)
    if joint or matched or heteroskedastic or physics or multifidelity:
        indices = np.linspace(0, len(x) - 1, min(48, len(x)), dtype=int)
        x, y = x[indices], y[indices]
    if multifidelity:
        from robotorchan.models import SingleTaskMultiFidelityGP

        # Analytic low-fidelity surrogate, calibrated exclusively on fit recordings.
        # This is not an independently validated mechanical simulator.
        grid = torch.linspace(0, 1, 16, dtype=x.dtype).unsqueeze(-1)
        speed = (1797.0 - 67.0 * x) / 1797.0
        grid_speed = (1797.0 - 67.0 * grid) / 1797.0
        models = []
        for channel in range(y.shape[1]):
            exponent = 2 if channel < 2 else 4
            amplitude = (torch.expm1(y[:, channel:channel + 1]) / speed**exponent).median()
            low = torch.log1p(amplitude * grid_speed**exponent)
            train_x = torch.cat((
                torch.cat((grid, torch.zeros_like(grid)), dim=-1),
                torch.cat((x, torch.ones_like(x)), dim=-1),
            ))
            train_y = torch.cat((low, y[:, channel:channel + 1]))
            model = SingleTaskMultiFidelityGP(train_x, train_y, data_fidelities=[1])
            model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
            model.eval()
            models.append(model)

        def score(features, conditions):
            query = torch.as_tensor(conditions[:, None] / 3.0, dtype=torch.double)
            query = torch.cat((query, torch.ones_like(query)), dim=-1)
            observed = torch.as_tensor(np.log1p(features), dtype=torch.double)
            with torch.no_grad():
                z = torch.cat([
                    gaussian_model_scores(model, query, observed[:, i:i + 1])
                    for i, model in enumerate(models)
                ], dim=-1)
            return z.square().mean(dim=-1).sqrt().cpu().numpy()

        return score
    if physics:
        from robotorchan.physics import PhysicsMean

        # Nominal rotational speed decreases approximately linearly with load.
        # Acceleration amplitude scales as omega squared for fixed displacement;
        # spectral energy scales as omega to the fourth power.
        models = []
        speed = (1797.0 - 67.0 * x[:, 0]) / 1797.0
        for channel in range(y.shape[1]):
            exponent = 2 if channel < 2 else 4
            amplitude = (torch.expm1(y[:, channel]) / speed.pow(exponent)).median().item()

            def physical_mean(z, amplitude=amplitude, exponent=exponent):
                ratio = (1797.0 - 67.0 * z[..., 0]) / 1797.0
                return torch.log1p(amplitude * ratio.pow(exponent))

            model = SingleTaskGP(
                x, y[:, channel:channel + 1],
                mean_module=PhysicsMean(physical_mean), outcome_transform=None,
            )
            model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
            model.eval()
            models.append(model)

        def score(features, conditions):
            query = torch.as_tensor(conditions[:, None] / 3.0, dtype=torch.double)
            observed = torch.as_tensor(np.log1p(features), dtype=torch.double)
            with torch.no_grad():
                z = torch.cat([
                    gaussian_model_scores(model, query, observed[:, i:i + 1])
                    for i, model in enumerate(models)
                ], dim=-1)
            return z.square().mean(dim=-1).sqrt().cpu().numpy()

        return score
    if heteroskedastic:
        models = []
        for channel in range(y.shape[1]):
            model = HeteroskedasticSingleTaskGP(x, y[:, channel:channel + 1])
            model.fit(iterations=1, optimizer_kwargs={"options": {"maxiter": 40}})
            model.eval()
            models.append(model)

        def score(features, conditions):
            query = torch.as_tensor(conditions[:, None] / 3.0, dtype=torch.double)
            observed = torch.as_tensor(np.log1p(features), dtype=torch.double)
            with torch.no_grad():
                z = torch.cat([
                    heteroskedastic_model_scores(model, query, observed[:, i:i + 1])
                    for i, model in enumerate(models)
                ], dim=-1)
            return z.square().mean(dim=-1).sqrt().cpu().numpy()

        return score
    if joint:
        tasks = list(range(y.shape[1]))
        long_x = torch.cat([
            torch.cat((x, x.new_full((len(x), 1), task)), dim=1) for task in tasks
        ])
        model = MultiTaskGP(
            long_x, y.T.reshape(-1, 1), task_feature=1, output_tasks=tasks
        )
    else:
        model = SingleTaskGP(x, y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 40}})
    model.eval()

    def score(features, conditions):
        query = torch.as_tensor(conditions[:, None] / 3.0, dtype=torch.double)
        observed = torch.as_tensor(np.log1p(features), dtype=torch.double)
        if joint:
            return joint_gaussian_model_scores(model, query, observed).nis
        with torch.no_grad():
            z = gaussian_model_scores(model, query, observed)
        return z.square().mean(dim=-1).sqrt().cpu().numpy()

    return score


def evaluate(manifest, root, *, include_gp=False, physical_features=False):
    """Manifest rows identify independent recordings, not individual windows."""
    groups = {"fit": [], "calibration": [], "test": []}
    seen = set()
    loads = {key: [] for key in groups}
    for row in manifest:
        path = root / row["path"]
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"] or digest in seen:
            raise ValueError("Recording checksum mismatch or duplicate recording.")
        seen.add(digest)
        split = row["split"]
        fault = row["fault"]
        if not isinstance(fault, bool) or (split != "test" and fault):
            raise ValueError("Fit and calibration must contain normal recordings only.")
        wave = np.load(path, allow_pickle=False)
        if physical_features:
            features = bearing_features(wave, row["sample_rate"], row["nominal_rpm"])
        else:
            features = waveform_features(wave, row["sample_rate"])
        groups[split].append((features, fault))
        loads[split].append(np.full(len(features), row.get("load_hp", np.nan)))
    if len({row["sample_rate"] for row in manifest}) != 1:
        raise ValueError("Recordings must share a sampling rate; resample explicitly first.")
    if not all(groups.values()):
        raise ValueError("Independent fit, calibration and test recordings are required.")
    train = np.concatenate([x for x, _ in groups["fit"]])
    cal = np.concatenate([x for x, _ in groups["calibration"]])
    test = np.concatenate([x for x, _ in groups["test"]])
    labels = np.concatenate([np.full(len(x), y) for x, y in groups["test"]])
    if len(np.unique(labels)) != 2:
        raise ValueError("Test recordings must include normal and fault conditions.")
    methods = ["mad", "isolation_forest", "pca_spe", "pca_t2"]
    if include_gp:
        methods.extend(["conditional_ridge", "conditional_gp_z"])
        if all(np.isfinite(np.concatenate(v)).all() for v in loads.values()):
            methods.extend([
                "load_conditioned_gp", "load_conditioned_gp_matched", "load_multitask_nis",
                "load_heteroskedastic_gp", "load_physics_gp", "load_multifidelity_gp",
            ])
    results = {}
    for method in methods:
        if method.startswith("load_"):
            scorer = load_conditioned_scorer(
                train, np.concatenate(loads["fit"]), joint=method == "load_multitask_nis",
                matched=method == "load_conditioned_gp_matched",
                heteroskedastic=method == "load_heteroskedastic_gp",
                physics=method == "load_physics_gp",
                multifidelity=method == "load_multifidelity_gp",
            )
            reference = scorer(cal, np.concatenate(loads["calibration"]))
            scores = scorer(test, np.concatenate(loads["test"]))
        else:
            scorer = (
                secom_conditional_scorer(method, train, 13)
                if method.startswith("conditional_") else classical(method, train, 13)
            )
            reference = scorer(cal)
            scores = scorer(test)
        calibrator = RankCalibrator(alpha=0.05, score_id=method, profile_id="vibration-v1")
        calibrator.fit(reference[np.isfinite(reference)])
        result = calibrator.detect(scores)
        finite = np.isfinite(scores)
        alerts = result.decision == "alert"
        recording_alert_fractions = []
        offset = 0
        for features, fault in groups["test"]:
            end = offset + len(features)
            recording_alert_fractions.append({
                "fault": fault,
                "windows": len(features),
                "alert_fraction": float(alerts[offset:end].mean()),
            })
            offset = end
        results[method] = {
            "recording_alert_fractions": recording_alert_fractions,
            "average_precision": float(average_precision_score(labels[finite], scores[finite]))
            if finite.any() and len(np.unique(labels[finite])) == 2 else None,
            "recall": float(alerts[labels].mean()),
            "false_alarm_fraction": float(alerts[~labels].mean()),
            "abstention_fraction": float((result.decision == "abstain").mean()),
            "test_recordings": len(groups["test"]),
            "test_windows": len(test),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--gp", action="store_true")
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(json.dumps(evaluate(rows, args.manifest.parent, include_gp=args.gp), indent=2))


if __name__ == "__main__":
    main()
