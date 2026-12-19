import pytest


def pytest_addoption(parser):
    parser.addoption("--mnist", action="store_true",
                     help="also run the image benchmarks on real MNIST (downloads about 11 MB once)")


@pytest.fixture(params=["synthetic", pytest.param("mnist", marks=pytest.mark.mnist)])
def source(request):
    """Image source for a benchmark: offline synthetic digits always, MNIST with --mnist."""
    if request.param == "mnist":
        if not request.config.getoption("--mnist"):
            pytest.skip("real MNIST: run with --mnist")
        from weaksup.data import mnist

        if not mnist.available():
            pytest.skip("could not download MNIST (python -m weaksup.data.mnist shows why)")
    return request.param

