<!-- This README is also the description of the package on PyPI, which displays it
    without the other files of the repository: every link and image must be absolute.
    Link to https://github.com/fmargall/luxmachina/blob/main/<path>, and show the images
    from https://raw.githubusercontent.com/fmargall/luxmachina/main/<path>. -->

# Lux Machina

[![CI][ci-badge]][ci-workflow]
[![Documentation][docs-badge]][docs]

Differentiable GPU light tracer for optical system design and metrology, built on NVIDIA Warp. Read the [documentation][docs] to get started.

## Installation

```bash
pip install luxmachina
```

Lux Machina requires Python 3.13 or later.

## Usage

```python
import luxmachina

print(luxmachina.__version__)
```

## Contributing

Bug reports, questions and contributions are welcome: see the
[contributing guide][contributing] to set up a development environment. Everyone taking
part in the project is expected to follow the [Code of Conduct][code-of-conduct].

## Citation

If you use Lux Machina in your research, please cite it with the metadata of
[`CITATION.cff`][citation], also available through the "Cite this repository" button
of GitHub.

## License

Lux Machina is distributed under the [AGPL-3.0-or-later][license] license.

---

<div align="center">

<small>*This repository was* [<img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-black.json" alt="made with Copier" align="absmiddle">][copier] *using the [Scientific Python Template][template].*</small>

</div>

[ci-badge]: https://github.com/fmargall/luxmachina/actions/workflows/ci.yml/badge.svg
[ci-workflow]: https://github.com/fmargall/luxmachina/actions/workflows/ci.yml
[docs-badge]: https://github.com/fmargall/luxmachina/actions/workflows/docs.yml/badge.svg
[docs]: https://fmargall.github.io/luxmachina/
[contributing]: https://github.com/fmargall/luxmachina/blob/main/CONTRIBUTING.md
[code-of-conduct]: https://github.com/fmargall/luxmachina/blob/main/CODE_OF_CONDUCT.md
[citation]: https://github.com/fmargall/luxmachina/blob/main/CITATION.cff
[license]: https://github.com/fmargall/luxmachina/blob/main/LICENSE.txt
[copier]: https://github.com/copier-org/copier
[template]: https://github.com/fmargall/scientific-python-template
