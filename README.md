# Servalcat
[![Build](https://github.com/keitaroyam/servalcat/workflows/CI/badge.svg)](https://github.com/keitaroyam/servalcat/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/servalcat?color=blue)](https://pypi.org/project/servalcat/)

**S**tructur**e** **r**efinement and **val**idation for **c**rystallography and single p**a**r**t**icle analysis

Servalcat provides standalone atomic model refinement programs:
  * `servalcat_refine_spa`: cryo-EM SPA refinement
  * `servalcat_refine_xtal`: crystallographic refinement
  * `servalcat_refine_geom`: geometry optimization

Refmac5 integration:
* `refmacat`: behaves as Refmac, but uses GEMMI for restraint generation instead of MAKECIF
* `servalcat refine_spa` / `servalcat refine_cx`: Refmac5-based SPA and small-molecule refinement pipelines (legacy; will be retired in a future release in favor of servalcat_refine_*)

and subcommands for map calculation, data processing, and utilities.

## Installation

```shell
# PyPI
pip install servalcat

# Conda
conda install conda-forge::servalcat
```
will install the stable version.

Starting from ver. 0.4.146, a pre-release version of GEMMI is bundled with Servalcat by default.
The current version in use is 0.7.6-dev ([v0.7.5-261-gedac9cd3](https://github.com/project-gemmi/gemmi/commit/edac9cd)).

To use the Refmac5 related commands, you also need to install [CCP4](https://www.ccp4.ac.uk/). For "No Refmac5" commands, you may just need [the monomer library](https://github.com/MonomerLibrary/monomers) if CCP4 is not installed.

### Installing the latest (unstable) version

1. Go to https://github.com/keitaroyam/servalcat/actions/workflows/ci.yml and click on the latest (top) one
2. Download "wheels2" from the Artifacts section (note: a GitHub account is required)
3. Unzip the file and provide the path to the directory using the `--find-links` option: `python -mpip install -U --find-links=wheels2 servalcat`

## Usage
Please read the documentation: https://servalcat.readthedocs.io/en/latest/

## References
* [Yamashita, K., Wojdyr, M., Long, F., Nicholls, R. A., Murshudov, G. N. (2023) "GEMMI and Servalcat restrain REFMAC5" *Acta Cryst.* D**79**, 368-373](https://doi.org/10.1107/S2059798323002413)
* [Yamashita, K., Palmer, C. M., Burnley, T., Murshudov, G. N. (2021) "Cryo-EM single particle structure refinement and map calculation using Servalcat" *Acta Cryst. D***77**, 1282-1291](https://doi.org/10.1107/S2059798321009475)
