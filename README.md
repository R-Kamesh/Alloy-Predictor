# Alloy-Predictor

Machine learning framework for predicting High-Entropy Alloy (HEA) properties
(density, hardness, and related descriptors) and using those predictors to
drive a genetic-algorithm search for optimal alloy compositions.

Built for MSE643 (AlloyForge). The project is split into three independent
layers — data loading, property prediction, and composition optimization —
each defined behind an abstract base class so new datasets, models, or
optimizers can be added without touching the rest of the codebase.

---

## Architecture

```
BaseDataLoader              BasePredictor              BaseOptimizer
      │                           │                           │
      ▼                           ▼                           ▼
HEADataLoader        LinearRegressionPredictor      GeneticAlgorithm
                      SVMRegressionPredictor               │
                      NeuralNetworkPredictor          ┌─────┴─────┐
                      XGBoostPredictor            Population   Chromosome
                      (Random Forest — planned)
```

- **`BaseDataLoader`** (`data/base_data_loader.py`) defines the
  `load_data() → preprocess() → split()` pipeline. `HEADataLoader` is the
  concrete implementation for the HEA phase dataset.
- **`BasePredictor`** (`models/base_model.py`) defines the
  `fit / predict / score / save / load` contract every model follows, so the
  optimizer can call any predictor the same way regardless of the underlying
  library.
- **`BaseOptimizer`** (`optimizers/base_optimizer.py`) defines the interface
  for anything that searches for an optimal composition. `GeneticAlgorithm`
  (`optimizers/genetic/`) is the current implementation, built from
  `Population` and `Chromosome` primitives.

Design rationale for the optimizer layer (SRP, decoupling evaluation from
selection, mutation-vs-query separation, etc.) is written up in
[`optimizers/learnings.md`](src/alloy_prediction/optimizers/learnings.md).

---

## Project Structure

```
Alloy-Predictor/
├── pyproject.toml
├── uv.lock
├── .python-version              # 3.14
├── .gitmodules                  # external/manim (optional, for visualizations)
└── src/alloy_prediction/
    ├── data/
    │   ├── base_data_loader.py
    │   ├── hea_data_loader.py
    │   └── data_files/           # HEA phase datasets (CSV/XLSX)
    ├── models/
    │   ├── base_model.py
    │   ├── linear_regression.py
    │   ├── svm_regression.py
    │   ├── neural_network.py
    │   └── xgboost.py
    └── optimizers/
        ├── base_optimizer.py
        ├── learnings.md
        ├── genetic/
        │   ├── chromosome.py
        │   ├── population.py
        │   └── genetic_algorithm.py
        └── example/genetic/
            └── density_calc_maximizing.py
```

---

## Models

Each predictor wraps a scikit-learn (or XGBoost) model behind `BasePredictor`
and exposes a `train_named_<model>_predictor(loader)` helper that trains the
model and registers it as `hardness_predictor` / `density_predictor` based on
the loader's target column.

| Model | File | Notes |
| :--- | :--- | :--- |
| Linear Regression | `models/linear_regression.py` | Plain `sklearn.linear_model.LinearRegression` |
| SVM Regression | `models/svm_regression.py` | `SVR` in a `Pipeline` with median imputation + `StandardScaler` |
| Neural Network | `models/neural_network.py` | `MLPRegressor`, records loss curve / best loss in `training_history` |
| XGBoost | `models/xgboost.py` | `XGBRegressor`, adds `evaluate()` (R²/MAE/MSE/RMSE) and `feature_importance()` |
| Random Forest | *planned* | Not yet implemented in this repo — used in the project's comparative evaluation (see Results) but no `models/random_forest.py` exists yet |

**Known issue:** `models/xgboost.py` currently imports
`BasePredictor` from `alloy_prediction.predictors.base_model`, but the module
actually lives at `alloy_prediction.models.base_model` — this import needs
fixing before `XGBoostPredictor` will load.

---

## Data

`HEADataLoader` (`data/hea_data_loader.py`) loads a HEA phase dataset and:

- strips whitespace from column names, drops rows with a missing/blank target
- extracts numeric values out of messy processing columns (e.g. `"1000?"` → `1000`)
- drops excluded columns (identifiers, leakage-prone or unusable fields)
- one-hot encodes remaining categorical columns
- splits into train/test via `train_test_split`, with optional stratification

Datasets live in `data/data_files/`, including the HEA phase dataset and the
DISMA high-entropy-alloy research dataset.

---

## Optimizer

`GeneticAlgorithm` evolves a `Population` of `Chromosome`s (alloy
compositions) toward a target property using a predictor as the fitness
function:

1. Evaluate the current population's fitness via `predictor(composition)` → `objective(...)`.
2. Carry the best individual over unchanged (elitism).
3. Select parents (`selector_function`), apply `crossover`, then `mutator`.
4. Repeat until `optimization_stopping_function` signals convergence (e.g. fitness stagnation).

`optimizers/example/genetic/density_calc_maximizing.py` is a full worked
example: it trains an SVM and a Neural Network predictor on `Density_calc`,
then runs two independent GA searches (one per predictor) over alloy
compositions from a 25-element palette.

---

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone --recurse-submodules https://github.com/R-Kamesh/Alloy-Predictor.git
cd Alloy-Predictor
uv sync
```

Requires Python ≥ 3.12 (`.python-version` pins 3.14 for local development).

Core dependencies: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`.
Dev dependencies: `pytest`, `ruff`, `basedpyright`.

---

## Usage

```python
from alloy_prediction.data.hea_data_loader import HEADataLoader
from alloy_prediction.models.svm_regression import train_svm_regression_predictor

loader = HEADataLoader(
    csv_path="src/alloy_prediction/data/data_files/HEA Phase DataSet v1d.csv",
    target="Density_calc",
    excluded_columns=["Alloy", "Alloy ID", "References"],  # trim as needed
)
loader.prepare()

predictor, r2 = train_svm_regression_predictor(loader)
print(f"R² = {r2:.3f}")
```

Run the end-to-end GA example directly:

```bash
uv run python -m src.alloy_prediction.optimizers.example.genetic.density_calc_maximizing
```

---

## Results

Comparative evaluation across all five predictor models (R² on held-out test
data) and their performance as the fitness function inside the GA:

| Predictor | R² | GA Best Fitness | GA Generations to Converge |
| :--- | :--- | :--- | :--- |
| Random Forest | 0.987 | **11.928** | 67 |
| XGBoost | 0.987 | 13.349 | 153 |
| SVM Regression | 0.921 | 13.636 | 245 |
| Neural Network | 0.963 | 43.977 | **57** |
| Linear Regression | 0.947 | 301.150 | 76 |

**Random Forest** gives the best combination of predictive accuracy and GA
convergence, though it isn't implemented in this repo yet (see Models above).
Among the implemented predictors, **XGBoost** is the strongest current choice.
Linear Regression should be avoided as a GA fitness function — it performs
adequately as a plain regressor (R² = 0.947) but the GA stalls badly against
its fitness landscape (301.150).

---

## Roadmap

- [ ] Implement `RandomForestPredictor` (highest-priority gap vs. the report)
- [ ] Fix `models/xgboost.py` import path
- [ ] Ridge / Lasso / ElasticNet variants for linear regression
- [ ] Hardness-target GA example (currently only `Density_calc` has a worked example)

---

## License

No license specified yet.
