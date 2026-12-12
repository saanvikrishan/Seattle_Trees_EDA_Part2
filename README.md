# Seattle Trees EDA: Housing Permits and Canopy Change

This project explores the relationship between residential building activity,
street-tree planting, and tree-canopy change across Seattle's urban forestry
management units from 2016 through 2021.

## Project structure

- `src/eda.py`: downloads the source ArcGIS layers, filters and joins the data,
  creates dataset profiles and visualizations, and writes the run log.
- `src/statistics.py`: performs the correlation, permutation test, regression,
  diagnostic checks, bootstrap interval, and leave-one-out analysis.
- `tests/test_eda.py`: tests date filtering, field selection, housing-density
  calculations, and dataset-summary helpers.
- `data/raw/`: downloaded GeoJSON source layers included with this repository.
- `outputs/`: generated tables, statistical results, run log, and figures.

## Requirements

Python 3.10 or newer is recommended. The analysis uses GeoPandas, Matplotlib,
NumPy, pandas, Requests, SciPy, and Statsmodels. Testing and style checking use
pytest and flake8.

## Installation

From the repository's root directory, create and activate a virtual environment,
then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the analysis

From the repository root, run:

```bash
python -m src.eda
```

The program retrieves the current public ArcGIS layers, filters date-based
records to 2016-2021, joins permit and tree records to canopy management units,
then writes the analysis tables and figures to `outputs/`. An internet
connection is required because the script downloads the source layers when it
runs. Existing files in `data/raw/` are retained as copies of the data used in
the project, but the main program refreshes them from the public services.

## Run the tests

From the repository root:

```bash
python -m pytest -q
```

## Check code style

From the repository root:

```bash
python -m flake8 src tests
```

## Reproduce the submitted outputs

1. Clone or download this repository.
2. Install the requirements using the commands above.
3. Run `python -m src.eda` from the repository root.
4. Run `python -m pytest -q` to check the helper functions.
5. Review the generated CSV files, regression summary, run log, and PNG files
   in `outputs/`.

The tree-removal analysis is intentionally not calculated unless a verified
removal-date field and a suitable historical inventory denominator are
available. The run log records this limitation rather than treating an
expiration-date field as a tree-removal date.
