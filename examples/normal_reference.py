"""Run MAD and optional scikit-learn estimators with independent calibration."""

import argparse

import numpy as np

from robotorchan_anomaly import MADDetector, RankCalibrator, pca_scores


def report(name, normal_scores, scores):
    calibrator = RankCalibrator(alpha=0.01, score_id=name, profile_id="synthetic-v1")
    result = calibrator.fit(normal_scores).detect(scores)
    print(name, result.p_value.tolist(), result.decision.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classical", action="store_true")
    options = parser.parse_args()
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(128, 2))
    X_cal = rng.normal(size=(199, 2))
    X_test = np.array([[0.0, 0.0], [8.0, -8.0]])

    mad = MADDetector().fit(X_train)
    report("MAD", mad.score_samples(X_cal), mad.score_samples(X_test))

    if options.classical:
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest

        forest = IsolationForest(random_state=42).fit(X_train)
        report("Isolation Forest", -forest.score_samples(X_cal), -forest.score_samples(X_test))
        pca = PCA(n_components=1).fit(X_train)
        _, calibration_spe = pca_scores(pca, X_cal)
        _, test_spe = pca_scores(pca, X_test)
        report("PCA SPE", calibration_spe, test_spe)


if __name__ == "__main__":
    main()
