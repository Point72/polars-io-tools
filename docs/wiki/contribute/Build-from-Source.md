`polars-io-tools` is written in Python. While prebuilt wheels are provided for end users, it is also straightforward to build `polars-io-tools` from either the Python [source distribution](https://packaging.python.org/en/latest/specifications/source-distribution-format/) or the GitHub repository.

- [Make commands](#make-commands)
- [Prerequisites](#prerequisites)
- [Clone](#clone)
- [Install Python dependencies](#install-python-dependencies)
- [Build](#build)
- [Lint and Autoformat](#lint-and-autoformat)
- [Testing](#testing)
- [Benchmarking](#benchmarking)

## Make commands

As a convenience, `polars-io-tools` uses a `Makefile` for commonly used commands. You can print the main available commands by running `make` with no arguments

```bash
> make

build                          build the library
clean                          clean the repository
fix                            run autofixers
install                        install library
lint                           run lints
test                           run the tests
```

## Prerequisites

`polars-io-tools` has a few system-level dependencies which you can install from your machine package manager. Other package managers like `conda`, `nix`, etc, should also work fine.

## Clone

Clone the repo with:

```bash
git clone https://github.com/Point72/polars-io-tools.git
cd polars-io-tools
```

## Install Python dependencies

Python build and develop dependencies are specified in the `pyproject.toml`, but you can manually install them:

```bash
make requirements
```

Note that these dependencies would otherwise be installed normally as part of [PEP517](https://peps.python.org/pep-0517/) / [PEP518](https://peps.python.org/pep-0518/).

## Build

Build the python project in the usual manner:

```bash
make build
```

## Lint and Autoformat

`polars-io-tools` has linting and auto formatting.

| Language | Linter      | Autoformatter | Description |
| :------- | :---------- | :------------ | :---------- |
| Python   | `ruff`      | `ruff`        | Style       |
| Markdown | `mdformat`  | `mdformat`    | Style       |
| Markdown | `codespell` |               | Spelling    |

**Python Linting**

```bash
make lint-py
```

**Python Autoformatting**

```bash
make fix-py
```

**Documentation Linting**

```bash
make lint-docs
```

**Documentation Autoformatting**

```bash
make fix-docs
```

## Testing

`polars-io-tools` has extensive Python tests. The tests can be run via `pytest`. First, install the Python development dependencies with

```bash
make develop
```

**Python**

```bash
make test
```

The property tests use [Hypothesis](https://hypothesis.readthedocs.io), which the `develop` extra
installs. They run a quick profile of 50 examples per test by default. Set
`HYPOTHESIS_PROFILE=hunt` for 2,000 examples per test, a longer search for bugs. Each property test
sits in the test file of the module it checks, for example the filter readers:

```bash
HYPOTHESIS_PROFILE=hunt python -m pytest polars_io_tools/tests/io_sources/test_dnf_visitor.py
```

CI sets `HYPOTHESIS_PROFILE=ci`, the quick profile with a fixed order of examples, which prints
a blob to reproduce a failure with `@reproduce_failure`.

Tests marked `gap` pin a pushdown that Polars could perform but does not, so that a change in
Polars shows up as a test failure. Select them with `-m gap`.

## Benchmarking

`polars-io-tools` benchmarks live in `polars_io_tools/benchmarks` and use [`pytest-benchmark`](https://pytest-benchmark.readthedocs.io/), driven by [`benched`](https://github.com/1kbgz/benched). Cases marked `ci` are small enough to run on every change, while cases marked `full` only run as part of the complete sweep.

**Quick benchmark subset** (no timing, used by CI)

```bash
make benchmark-ci
```

**Full benchmark suite**

```bash
make benchmark
```

**List, publish, and view benchmark results**

```bash
make benchmark-list
make benchmark-publish
make benchmark-view
```
