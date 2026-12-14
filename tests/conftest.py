import pytest

from rul.synthetic import make_synthetic_subset


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("cmapss")
    make_synthetic_subset(d, "FD001", n_train=24, n_test=10, n_conditions=1, seed=0)
    make_synthetic_subset(d, "FD002", n_train=24, n_test=10, n_conditions=6, seed=1)
    return d
