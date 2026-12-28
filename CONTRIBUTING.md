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
ruff check
pytest -m "not timing" --ignore tests/test_examples.py
pytest tests/test_examples.py
```

The last one runs every script in `examples/`. That takes about twice as long as all other Python tests, so only one
job does it. The version of ruff is pinned in `pyproject.toml`. Start with the tests that your change touches:

```bash
pytest tests/test_thief.py
pytest tests/test_boost_from.py::test_unknown_starts_are_refused
cargo test --release -p hboost-core --test boosting missing_targets_and_zero_weights_are_ignored
```

Tests marked `timing` measure how long training takes. They need an idle machine and do not run in CI.

`main` requires one check, `tests`, which passes when every other job of the workflow did. GitHub has too few runners
for macOS and cancels a job that gets none within 15 minutes. `tests` accepts that with a warning, but not a test that
fails there. The macOS job runs on an Intel Mac, as jobs for Apple silicon are the ones that get no runner. Once they
do again, set `runs-on` of that job to `macos-latest`, and list `macos-aarch64` in the Release and Nightly workflows.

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
(cd packages/cuda && maturin develop --release)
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
  To test settings with every strategy, use `each_once` from `tests/grids.py` rather than all combinations. A new kind of
  model, or a parameter that is saved in a way of its own, needs a line in `MODELS` in `tests/test_save.py`.
- Describe what users will notice under "Unreleased" in `CHANGELOG.md`. Say so if forecasts change, or if saved models
  behave differently.
- If a change is only meant to be faster, forecasts should stay the same bit for bit. Say in the pull request how you
  checked that.

## Releases

The version is in `Cargo.toml` only. To release, set it there, move the "Unreleased" changes in `CHANGELOG.md` under that
version, and push a tag such as `v0.1.0`. The Release workflow then builds and tests the packages, uploads them to PyPI
and makes a GitHub release. A version on PyPI cannot be replaced, so run the workflow by hand first: that only builds and
tests. Tick "Also test the wheel for Apple silicon" there: a release by tag only tests the wheel for Intel Macs, as
GitHub often has no runner for the other. If the job gets none, run it again later. Linux builds both wheels for
macOS. If no runner is free to test the one for Intel Macs, the release goes on with a warning. The Nightly workflow
makes a prerelease of `main` on GitHub after every day with new commits.

`hboost-cuda` is not released yet. The workflows build it, but only the nightly prereleases on GitHub hold it. Do not add an
extra to `pyproject.toml` that names it before the project exists on PyPI: until then, anyone could upload a package of
that name. To release it:

1. Run `compare_devices.py` next to a CPU that people train on. `trajectory` and `step` should be at least 1.5 times as fast.
2. On PyPI, add `hboost-cuda` as a pending trusted publisher: this repository, the workflow `release.yml` and the environment
   `pypi`.
3. In `release.yml`, upload the artifacts `cuda-*` after those of `hboost`, and add them to the GitHub release. Commit `f2bf9cf`
   has a job for that.
4. Add the extra `cuda = ["hboost-cuda"]`, and name `pip install "hboost[cuda]"` wherever the package is called unreleased:
   `_device.py`, the docstring of `device`, `README.md`, `docs/gpu.md`, `packages/cuda/README.md` and `CHANGELOG.md`.

[Read the Docs](https://app.readthedocs.org/projects/hboost/) builds the documentation by itself, set up in
`.readthedocs.yaml`: [`latest`](https://hboost.readthedocs.io/en/latest/) from `main`, and
[`stable`](https://hboost.readthedocs.io/en/stable/) from the newest release tag. It does not wait for the Release
workflow. After a release, check there that `stable` was built from the new tag.
