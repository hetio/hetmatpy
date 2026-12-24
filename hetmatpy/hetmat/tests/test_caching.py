import pytest
import scipy.sparse

import hetmatpy.degree_weight
import hetmatpy.hetmat.caching
from hetmatpy.testing import get_graph


@pytest.mark.parametrize("allocate_GB", [0, 0.1])
def test_path_count_priority_cache(tmpdir, allocate_GB):
    """
    Test PathCountPriorityCache by runnin the same DWWC computation three times.
    """
    hetmat = get_graph("bupropion-subgraph", hetmat=True, directory=tmpdir)
    cache = hetmatpy.hetmat.caching.PathCountPriorityCache(hetmat, allocate_GB)
    hetmat.path_counts_cache = cache
    print(cache.get_stats)

    # First run
    assert sum(cache.hits.values()) == 0
    row_ids, col_ids, matrix = hetmatpy.degree_weight.dwwc(
        graph=hetmat,
        metapath="CbGpPWpGaD",
        damping=0.5,
        dwwc_method=hetmatpy.degree_weight.dwwc_recursive,
    )
    assert sum(cache.hits.values()) > 0
    if allocate_GB == 0:
        assert cache.hits["memory"] == 0
        assert cache.hits["disk"] == 0
        assert cache.hits["absent"] == 4
    elif allocate_GB > 0:
        assert cache.hits["memory"] == 0
        assert cache.hits["disk"] == 0
        assert cache.hits["absent"] == 4

    # Second run
    row_ids, col_ids, matrix = hetmatpy.degree_weight.dwwc(
        graph=hetmat,
        metapath="CbGpPWpGaD",
        damping=0.5,
        dwwc_method=hetmatpy.degree_weight.dwwc_recursive,
    )
    if allocate_GB == 0:
        assert cache.hits["memory"] == 0
        assert cache.hits["disk"] == 0
        assert cache.hits["absent"] == 8
    elif allocate_GB > 0:
        assert cache.hits["memory"] == 1
        assert cache.hits["disk"] == 0
        assert cache.hits["absent"] == 4

    # Save DWWC matrix
    path = hetmat.get_path_counts_path("CbGpPWpGaD", "dwwc", 0.5, "npy")
    path.parent.mkdir(parents=True)
    hetmatpy.hetmat.save_matrix(matrix, path)

    # Third run
    row_ids, col_ids, matrix = hetmatpy.degree_weight.dwwc(
        graph=hetmat,
        metapath="CbGpPWpGaD",
        damping=0.5,
        dwwc_method=hetmatpy.degree_weight.dwwc_recursive,
    )
    if allocate_GB == 0:
        assert cache.hits["memory"] == 0
        assert cache.hits["disk"] == 1
        assert cache.hits["absent"] == 8
    elif allocate_GB > 0:
        assert cache.hits["memory"] == 2
        assert cache.hits["disk"] == 0
        assert cache.hits["absent"] == 4
    print(cache.get_stats)


@pytest.mark.parametrize("sparse_format", ["bsr", "coo", "csc", "csr", "dia"])
def test_get_matrix_size(sparse_format):
    matrix = scipy.sparse.identity(5, format=sparse_format)
    assert hetmatpy.hetmat.caching.get_matrix_size(matrix) >= matrix.data.nbytes


def test_approximate_dwpc_is_not_cached(tmpdir):
    """
    An exact request must not return the result of an approximate one.
    """
    hetmat = get_graph("disease-gene-example", hetmat=True, directory=tmpdir)
    metapath = hetmat.metagraph.metapath_from_abbrev("GiGiGiGiG")
    _, _, exact = hetmatpy.degree_weight.dwpc(hetmat, metapath, damping=0)
    hetmat.path_counts_cache = hetmatpy.hetmat.caching.PathCountPriorityCache(
        hetmat, allocate_GB=0.1
    )
    _, _, approx = hetmatpy.degree_weight.dwpc(
        hetmat, metapath, damping=0, approx_ok=True
    )
    assert abs(approx - exact).max() > 0
    _, _, matrix = hetmatpy.degree_weight.dwpc(hetmat, metapath, damping=0)
    assert abs(matrix - exact).max() == 0
