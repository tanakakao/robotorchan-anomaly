import numpy as np
import pytest

from robotorchan_anomaly import MADDetector, pca_scores


def test_mad_feature_scores_and_batch_invariance():
    detector = MADDetector().fit([[0, 8, np.nan], [1, 8, np.nan], [2, 8, np.nan]])
    query = [[1, 10, 0], [3, 10, 0], [np.nan, 9, 0]]
    np.testing.assert_allclose(detector.score_samples(query), [0, 2 * 0.6744897501960817, np.nan])
    assert np.isnan(detector.score_features(query)[:, 1:]).all()
    np.testing.assert_array_equal(
        detector.score_samples(query), [detector.score_samples([row])[0] for row in query]
    )
    assert detector.score_samples(np.empty((0, 3))).size == 0


def test_floor_and_failed_refit():
    detector = MADDetector(scale_floor=0.5).fit([[1.0], [1.0]])
    original = detector.score_samples([[2.0]])
    np.testing.assert_allclose(original, [2 * 0.6744897501960817])
    with pytest.raises(ValueError):
        detector.fit([[np.nan]])
    np.testing.assert_array_equal(detector.score_samples([[2.0]]), original)


@pytest.mark.parametrize("values", [[[np.inf]], [[-np.inf]], [1.0], [[1.0, 2.0]]])
def test_mad_rejects_invalid_query(values):
    detector = MADDetector().fit([[0], [1], [2]])
    with pytest.raises(ValueError):
        detector.score_samples(values)


def test_pca_public_projection_and_batch_invariance():
    sklearn = pytest.importorskip("sklearn.decomposition")
    train = [[-2, -1], [-1, 0], [1, 0], [2, 1]]
    query = [[1.0, 0.5], [4.0, -3.0]]
    pca = sklearn.PCA(n_components=1).fit(train)
    whitened = sklearn.PCA(n_components=1, whiten=True).fit(train)
    t_squared, spe = pca_scores(pca, query)
    np.testing.assert_allclose(
        t_squared, (pca.transform(query) ** 2 / pca.explained_variance_).sum(1)
    )
    np.testing.assert_allclose(
        spe, ((query - pca.inverse_transform(pca.transform(query))) ** 2).sum(1)
    )
    np.testing.assert_allclose(pca_scores(whitened, query), [t_squared, spe])
    np.testing.assert_allclose(pca_scores(pca, query[:1]), [[t_squared[0]], [spe[0]]])
    with pytest.raises(ValueError, match="complete data"):
        pca_scores(pca, [[np.nan, 2.0]])
