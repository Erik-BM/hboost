# Contributing

## Setup

You need a Rust toolchain, Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv venv
source .venv/bin/activate
uv pip install --group dev maturin numpy
maturin develop --release
```

`maturin develop` compiles the Rust core into `python/hboost/`. Run it again after every change in `crates/`, or the
Python tests run against the old core. Changes in `python/` need no rebuild.

## Checks

The Test workflow runs these on every pull request, with the Python tests on Linux, Windows and macOS:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --release -p hboost-core
pytest -m "not timing"
```

The Python tests take several minutes, so start with the ones that your change touches:

```bash
pytest tests/test_thief.py
pytest tests/test_boost_from.py::test_unknown_starts_are_refused
cargo test --release -p hboost-core --test boosting missing_targets_and_zero_weights_are_ignored
```

Tests marked `timing` measure how long training takes. They need an idle machine and do not run in CI.

The workflow also builds the documentation, where any warning is an error. Use Python 3.13 in an environment of its own:

```bash
uv venv --python 3.13 .venv/docs
uv pip install --python .venv/docs -r docs/requirements.txt
.venv/docs/bin/mkdocs build --strict
```

## The GPU package

`hboost-cuda` in `packages/cuda` is the same core with the feature `cuda`. To build and test it you need Linux, an NVIDIA GPU
and the CUDA toolkit, on the `PATH` or in `CUDA_HOME`. No toolkit may be newer than the driver:

```bash
maturin develop --release -m packages/cuda/pyproject.toml
cargo test --release -p hboost-core --features cuda --lib cuda
pytest tests/test_device.py tests/test_cuda.py
python benchmarks/compare_devices.py
```

The last one trains the same models on both devices and fails if they are not close. CI has no GPU and only compiles the
package, so run these before a release that changes `crates/`, and say so in the pull request.

Without a toolkit, `.github/cuda-toolkit.sh DIR` unpacks the one that releases are built with. It does not take a newer g++ than
12, so install g++-12 and `export NVCC_PREPEND_FLAGS="-ccbin g++-12"`.

## Pull requests

- Branch from `main` and open the pull request against it.
- @Erik-BM maintains the project and reviews every pull request.
- Add tests for new behaviour: in `tests/` for the Python interface, in `crates/hboost-core/tests/` for the core.
- Describe what users will notice under "Unreleased" in `CHANGELOG.md`. Say so if forecasts change, or if saved models
  behave differently.
- If a change is only meant to be faster, forecasts should stay the same bit for bit. Say in the pull request how you
  checked that.

## Releases

The version is in `Cargo.toml` only. To release, set it there, move the "Unreleased" changes in `CHANGELOG.md` under that
version, and push a tag such as `v0.1.0`. The Release workflow then builds and tests the packages, uploads them to PyPI
and makes a GitHub release. A version on PyPI cannot be replaced, so run the workflow by hand first: that only builds and
tests. `hboost-cuda` goes along with the same version, as another project on PyPI that trusts the same workflow. Linux builds
the wheel for Apple silicon, as GitHub has few of those runners. If none is free to test the wheel, the release goes on with
a warning. The Nightly workflow makes a prerelease of `main` on GitHub after every day with new commits.

[Read the Docs](https://app.readthedocs.org/projects/hboost/) builds the documentation by itself, set up in
`.readthedocs.yaml`: [`latest`](https://hboost.readthedocs.io/en/latest/) from `main`, and
[`stable`](https://hboost.readthedocs.io/en/stable/) from the newest release tag. It does not wait for the Release
workflow. After a release, check there that `stable` was built from the new tag.
