import pytest
import torch

from tinygpt.hf_local import supervised_suffix
from tinygpt.tasks import label_example


def test_native_prefix_and_eos_are_explicit_and_single_shift():
    p, full = [12, 13, 14, 8], [12, 13, 14, 8, 19, 20, 2, 10]
    response = supervised_suffix(p, full, 2)
    assert response == [19, 20, 2]
    x, y = label_example(p,response,10,2)
    assert y.tolist() == [-100,-100,-100,19,20,2,-100,-100,-100,-100]
    assert x[3:6].tolist() == [8,19,20]
    assert int((y != -100).sum()) == 3


@pytest.mark.parametrize("full", [[12,13,15,8,9,2], [12,13,14,8,12], [12,13,14,8,2]])
def test_invalid_templates_raise(full):
    with pytest.raises(ValueError):
        supervised_suffix([12,13,14,8],full,2)
