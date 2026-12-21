"""A pytest plugin that runs the `prophet` package's own tests with augurs' backend.

prophet's wheel ships its tests, and their `--backend` option runs every
fitting test with the named backends. It takes several names, so give the
tests' path before it. From the repository root:

    PYTHONPATH=crates/pyaugurs/tests uv run --project crates/pyaugurs pytest \
        -p prophet_suite -p no:cacheprovider \
        "$(uv run --project crates/pyaugurs python -c \
            'import os, prophet; print(os.path.join(os.path.dirname(prophet.__file__), "tests"))')" \
        --backend AUGURS
"""

import pytest

# prophet tests that can't pass with augurs, by name, and why.
EXPECTED_FAILURES = {
    "test_fit_predict_large_numbers[AUGURS-absmax]": (
        "the expected RMSE comes from CmdStan's output, rounded to 6 significant figures; "
        "augurs gives the unrounded fit, the same as CmdStan with sig_figs=18"
    ),
    "test_sampling_warm_start[AUGURS]": "ProphetBackend can't sample yet",
}


def pytest_configure(config):
    import augurs

    augurs.register_prophet_backend()


def pytest_collection_modifyitems(items):
    for item in items:
        if reason := EXPECTED_FAILURES.get(item.name):
            item.add_marker(pytest.mark.xfail(reason=reason, strict=True))
