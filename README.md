# AI Solution Development Project

## Running in Docker (EDA notebook)

Build the image (from this folder):

```sh
docker build -t machine-eda .
```

**Open it in JupyterLab** at <http://localhost:8888>:

```sh
docker run --rm -p 127.0.0.1:8888:8888 machine-eda
```

Changes made inside the container are lost when it stops. To edit the real
`eda.ipynb` on your machine instead, mount the folder (PowerShell: use `${PWD}`):

```sh
docker run --rm -p 127.0.0.1:8888:8888 -v "$(pwd):/app" machine-eda
```

**Run it headless** and save the executed notebook to `output/eda.ipynb`:

```sh
docker run --rm -v "$(pwd)/output:/app/output" machine-eda \
  jupyter nbconvert --to notebook --execute eda.ipynb --output-dir output
```

Add `--to html` instead of `--to notebook` for a readable HTML report.

## Running the Task 2 pipeline

```sh
bash run.sh            # train, evaluate and compare the models (or: python src/train.py)
bash run.sh --tune     # tune each model's settings first, then train and compare
```

What it does:

1. **Data** (`src/pipeline.py`): on the first run it creates `data/machine_readings.db` (SQLite)
   from the CSV, then loads the data from it, cleans vibration, adds `temperature_missing` and
   splits by time (earliest 80 % train, latest 20 % test).
2. **Models** (`src/train.py`): for each model in `src/models/` (Random Forest, Logistic
   Regression, Decision Tree; models not written yet are skipped):
   - with `--tune`: search for better settings with time-ordered cross-validation on the
     training data, and save every setting tried to `outputs/<model>_tuning_results.csv`;
   - threshold check: compare recall and false alarms for several decision thresholds, on the
     newest part of the training data;
   - train on the training data and score on the test set (recall, precision, F1, accuracy,
     confusion matrix).
3. **Comparison** (`src/evaluate.py`): all models in one table, highest recall first, saved to
   `outputs/model_comparison.csv`. Fitted Logistic Regression and Decision Tree models
   are saved to `saved_model/`.

To check only the data step: `python src/pipeline.py`.
To check only the Logistic Regression (cross-validation, tuning, coefficients):
`python src/models/logisticregression.py`.
To check only the Decision Tree (cross-validation, tuning, feature importances, tree rules):
`python src/models/decisiontree.py`.

All settings (paths, features, target, split sizes, cleaning steps, model settings, tuning
and thresholds) are in `config.json`. To try another setup, copy it and run
`python src/train.py --config my_config.json`.

See `docs/code_explained.md` for a walkthrough of the model code.

### In Docker

`Dockerfile.train` builds an image just for training and evaluation (no Jupyter).
Running it trains, evaluates and compares the models; any extra arguments are passed
on to `train.py`:

```sh
docker build -f Dockerfile.train -t machine-train .
docker run --rm -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/saved_model:/app/saved_model" machine-train
docker run --rm -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/saved_model:/app/saved_model" machine-train --tune
```

The `-v` options copy the result CSVs to `outputs/` and the fitted models to `saved_model/`
on your machine (PowerShell: use `${PWD}`). To use another config, mount it and pass it on:
`docker run --rm -v "$(pwd)/my_config.json:/app/my_config.json" machine-train --config my_config.json`.

The EDA image can also run the pipeline: `docker run --rm machine-eda bash run.sh`.

## Contributors

| File | Written by |
| --- | --- |
| `src/pipeline.py` | Naing |
| `src/models/decisiontree.py` | Naing |
| `Dockerfile` | Naing |
| `Dockerfile.train` | Naing |
| `src/train.py` | Chloe |
| `src/evaluate.py` | Chloe |
| `src/models/logisticregression.py` | Chloe |
| `src/models/randomforest.py` | Dennis |
| `eda.ipynb` | Dennis |

`README.md`, `config.json` and `requirements.txt` are shared: the team
updates them together as each feature is added to the project.
