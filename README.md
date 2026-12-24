# hetmatpy: a Python 3 package for matrix operations of hetnets

[![Documentation](https://img.shields.io/badge/-Documentation-purple?logo=read-the-docs&style=for-the-badge)](https://hetio.github.io/hetmatpy/)
[![PyPI](https://img.shields.io/pypi/v/hetmatpy.svg?logo=PyPI&style=for-the-badge)](https://pypi.org/project/hetmatpy/)
[![GitHub Actions CI Build Status](https://img.shields.io/github/actions/workflow/status/hetio/hetmatpy/build.yaml?branch=main&label=actions&style=for-the-badge&logo=github&logoColor=white)](https://github.com/hetio/hetmatpy/actions)
[![Bio Tools Badge](https://img.shields.io/badge/biotools-hetmatpy-lightgray?style=for-the-badge)](https://bio.tools/hetmatpy)
[![SciCrunch RRID Badge](https://img.shields.io/badge/RRID-SCR__023409-lightgray?style=for-the-badge)](https://scicrunch.org/resolver/RRID:SCR_023409)

This codebase enables identifying the relevant network connections between a set of query nodes.
The method is designed to operate on hetnets (networks with multiple node or relationship types).

This project is still under development.
Use with caution.

## Installation

```shell
# install the latest release from PyPI
pip install hetmatpy

# install latest version on GitHub
pip install git+https://github.com/hetio/hetmatpy
```

## Development

```shell
# install the package and its dev dependency group
uv sync

# install git hooks
uv run prek install

# run all prek checks
uv run prek run --all-files

# run tests, which download example hetnets
uv run pytest

# preview the documentation, which requires Python 3.11 or later
uv run --group docs zensical serve
```

Maintainers create releases on [GitHub](https://github.com/hetio/hetmatpy/releases/new).
The release workflow then builds the distribution and uploads it to PyPI using [trusted publishing](https://docs.pypi.org/trusted-publishers/).
The version is inferred from the Git tag using [setuptools_scm](https://github.com/pypa/setuptools_scm/).

## Acknowledgments

This work is supported through a research collaboration with [Pfizer Worldwide Research and Development](https://www.pfizer.com/partners/research-and-development).
This work is funded in part by the Gordon and Betty Moore Foundation’s Data-Driven Discovery Initiative through Grants [GBMF4552](https://www.moore.org/grant-detail?grantId=GBMF4552) to Casey Greene and [GBMF4560](https://www.moore.org/grant-detail?grantId=GBMF4560) to Blair Sullivan.
