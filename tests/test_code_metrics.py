import numpy as np
import pytest

from src.code_metrics import code_semantics
from src.v3_diagnostics import _assignment_metrics, hungarian_code_assignment


@pytest.mark.parametrize("codes, labels", [(32, 22), (104, 26), (32, 16)])
def test_overcomplete_no_hungarian(codes, labels):
    counts = np.zeros((codes, labels), dtype=int)
    for code in range(codes):
        counts[code, code % labels] = 10
    stats = code_semantics(counts)
    assert stats["overcomplete"] and stats["code_purity"] == 1
    assert stats["oracle_one_to_one_accuracy"] is None
    diag = _assignment_metrics(counts)
    assert diag["codebook_purity"] == 1 and diag["oracle_one_to_one_accuracy"] is None
    with pytest.raises(ValueError, match="square"):
        hungarian_code_assignment(counts)  # Canonical AOST still requires a bijection.


def test_square_and_undercomplete_keep_original_oracle():
    assert code_semantics(np.eye(22))["oracle_one_to_one_accuracy"] == 1
    assert code_semantics(np.ones((2, 3)))["oracle_one_to_one_accuracy"] == 2 / 6
    assert code_semantics(np.zeros((32, 22)))["oracle_one_to_one_accuracy"] is None
    with pytest.raises(ValueError):
        code_semantics(np.array([[np.nan]]))
