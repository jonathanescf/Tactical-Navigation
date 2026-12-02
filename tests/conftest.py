import pytest


def pytest_addoption(parser): # create --show-plots argument and sets it to true when passed to pytest
    parser.addoption("--show-plots", action="store_true", default=False)

@pytest.fixture
def show_plots(request): # returns true if --show-plots is passed to pytest
    return request.config.getoption("--show-plots")