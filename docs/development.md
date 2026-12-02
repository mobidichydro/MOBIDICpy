# `mobidicpy` developer documentation

## Development install

```shell
# Create a virtual environment, e.g., with
python -m venv env

# Activate virtual environment (Linux/macOS)
source env/bin/activate

# Activate virtual environment (Windows PowerShell)
env\Scripts\Activate.ps1

# Make sure to have a recent version of pip and setuptools
python -m pip install --upgrade pip setuptools

# (from the project root directory)
# Install mobidicpy as an editable package with development and calibration dependencies
# (the calibration dependencies are required to run the tests)
python -m pip install --no-cache-dir --editable ".[dev,calibration]"
```

Alternatively, if you prefer using the Makefile:

```shell
make install-dev
```

This also installs the documentation dependencies and downloads the PEST++ executables.

## Running the tests

There are two ways to run tests.

The first way requires an activated virtual environment with the development tools installed:

```shell
pytest -v
```

Alternatively, using the Makefile:

```shell
make test
```


### Test coverage

In addition to just running the tests to see if they pass, they can be used for coverage statistics, i.e. to determine how much of the package's code is actually executed during tests.
In an activated virtual environment with the development tools installed, inside the package directory, run:

```shell
coverage run
coverage report
```

Or using the Makefile:

```shell
make coverage
```

To generate an HTML coverage report:

```shell
make coverage-html
```

`coverage` can also generate output in HTML and other formats; see `coverage help` for more information.

## Running linters locally

For linting and code formatting we use [ruff](https://docs.astral.sh/ruff/). Running the linters requires an
activated virtual environment with the development tools installed.

```shell
# Check code quality
ruff check .

# Fix code quality issues automatically
ruff check . --fix

# Format code
ruff format .
```

Or using the Makefile:

```shell
# Check code quality
make lint-check

# Fix code quality issues automatically
make lint

# Format code
make format
```

## Testing docs locally

To build the documentation locally, first make sure `mkdocs` and its dependencies are installed:
```shell
python -m pip install ".[doc]"
```

Or using the Makefile:
```shell
make install-doc
```

Then you can build the documentation and serve it locally with:
```shell
mkdocs serve
```

Or using the Makefile:
```shell
make docs-serve
```

This will return a URL (e.g. `http://127.0.0.1:8000/mobidicpy/`) where the docs site can be viewed.

## Versioning

Bumping the version across all files is done with [bump-my-version](https://github.com/callowayproject/bump-my-version), e.g.

```shell
bump-my-version bump major  # bumps from e.g. 0.3.2 to 1.0.0
bump-my-version bump minor  # bumps from e.g. 0.3.2 to 0.4.0
bump-my-version bump patch  # bumps from e.g. 0.3.2 to 0.3.3
```

Or using the Makefile:

```shell
make bump-major  # bumps from e.g. 0.3.2 to 1.0.0
make bump-minor  # bumps from e.g. 0.3.2 to 0.4.0
make bump-patch  # bumps from e.g. 0.3.2 to 0.3.3
```

Bump the version and commit the change to the `main` branch, then go to [Making a release](#making-a-release).

## Making a release

This section describes how to make a release:

### (1/2) Preparation

1. Verify that the information in CITATION.cff is updated.
2. Make sure the [version has been updated](#versioning) and pushed to `main`.
3. Run the unit tests with `pytest -v`.

### (2/2) GitHub

Make a [release on GitHub](https://github.com/mobidichydro/mobidicpy/releases/new), creating a new tag `vX.Y.Z` (e.g. `v0.3.3`) with `main` as the target.

Publishing the release (not marked as a pre-release) triggers the workflows that:

- upload the package to [PyPI](https://pypi.org/project/mobidicpy/);
- deploy the documentation for that version.
