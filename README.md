# AI Solution Development Project

Predict whether a machine needs maintenance (`maintenance_required` = 1) from its sensor
readings, so that an alert can be raised before a breakdown.

The project has two parts:

- **Task 1: Exploratory data analysis** (`eda.ipynb`): check the data, clean it, find which
  sensors are linked to maintenance and decide what the models may use.
- **Task 2: Machine learning pipeline** (`src/`): load the data through SQLite, clean and split
  it, then train, tune, evaluate and compare three classification models.

Both parts run in Docker.

## Folder structure

```
.
├── data/
│   └── proj_machine_readings.csv   # raw data: 100,000 readings (machine_readings.db is created from it)
├── eda.ipynb                       # Task 1: exploratory data analysis
├── src/
│   ├── pipeline.py                 # load (CSV -> SQLite), clean, split by time
│   ├── train.py                    # tune, threshold check, train and score every model
│   ├── evaluate.py                 # scores (recall, precision, F1, ...) and comparison table
│   └── models/
│       ├── randomforest.py
│       ├── logisticregression.py
│       └── decisiontree.py
├── config.json                     # all pipeline and model settings
├── run.sh                          # runs src/train.py (extra options are passed on)
├── requirements.txt                # pinned Python libraries
├── Dockerfile                      # image for the EDA notebook (JupyterLab)
├── Dockerfile.train                # image for training and evaluation
├── outputs/                        # created by the pipeline: result CSVs
└── saved_model/                    # created by the pipeline: fitted models (.pkl)
```

## Key findings from the EDA

Full details are in `eda.ipynb`. Sections 9 (Decisions) and 10 (Summary) give an overview.

1. **The data is clean overall.** There are no duplicates and the types are correct. There is
   one reading per minute from 50 machines, from 1 Jan to 11 Mar 2025.
2. **The classes are imbalanced.** 19.7 % of readings need maintenance. A model that always
   says "no maintenance" would already be about 80 % accurate, so accuracy alone is
   misleading.
3. **Two data problems were fixed:**
   - **Negative vibration (6.7 % of rows).** These are real readings saved with a wrong minus
     sign: without the sign they match the positive values, and the anomaly flag treats
     -85 like +85. Fix: take the absolute value.
   - **Missing temperature (14 % of rows).** The values are missing at random, the mean and
     median are almost the same (75 °C), and no other sensor can help guess them. Fix: fill
     with the **median** and add a `temperature_missing` column, because rows with a missing
     temperature need maintenance more often than real readings near 75 °C.
4. **Outliers are kept.** High temperatures are real readings, and all of them need
   maintenance.
5. **The target follows a rule:** `maintenance_required = anomaly_flag OR machine failed OR
   remaining life < 20 hours`. The derived columns (`anomaly_flag`, `downtime_risk`,
   `predicted_remaining_life`, `machine_status`, `failure_type`) are part of this rule, or
   only known after a failure. They are **not used for training**, because they would leak
   the answer.
6. **Only temperature and vibration matter.** Above **90 °C** or **80 mm/s**, 100 % of readings
   need maintenance. Humidity, pressure, energy use, machine and time of day show no link.
   A reading is also not linked to the same machine's previous reading, so each reading is
   predicted on its own.
7. **The sensors can explain about 45 % of maintenance cases at most.** The other cases come
   from machine failures and low remaining life, which do not show in the sensors. This
   limits the recall any sensor-only model can reach.

## The Task 2 pipeline

```sh
pip install -r requirements.txt   # once, if running outside Docker
bash run.sh                       # train, evaluate and compare the models (or: python src/train.py)
bash run.sh --tune                # tune each model's settings first, then train and compare
```

What it does:

1. **Data** (`src/pipeline.py`). On the first run it creates `data/machine_readings.db`
   (SQLite) from the CSV, then loads the data from it. It makes vibration positive, adds
   `temperature_missing`, keeps only the sensor columns and splits by time: the earliest
   80 % of rows are for training and the latest 20 % are for testing. Splitting by time
   matches real use (train on the past, predict the future).
2. **Models** (`src/train.py`). For each model in `src/models/`:
   - each model is an sklearn `Pipeline`. The median imputer (and the scaler, for Logistic
     Regression) is fitted on the training data only, so no information from the test set
     leaks in;
   - with `--tune`: it searches for better settings with time-ordered cross-validation
     (`TimeSeriesSplit`) on the training data, and saves every setting tried to
     `outputs/<model>_tuning_results.csv`;
   - threshold check: it compares recall and false alarms for several decision thresholds,
     on the newest part of the training data (the test set is not used);
   - it trains on all the training data and scores on the test set (recall, precision, F1,
     accuracy, confusion matrix).
3. **Comparison** (`src/evaluate.py`). All models go in one table, highest recall first,
   saved to `outputs/model_comparison.csv`. The fitted Logistic Regression and Decision Tree
   models are saved to `saved_model/`.

To check only the data step: `python src/pipeline.py`.
To check only the Logistic Regression (cross-validation, tuning, coefficients):
`python src/models/logisticregression.py`.
To check only the Decision Tree (cross-validation, tuning, feature importances, tree rules):
`python src/models/decisiontree.py`.

### Configuration

All settings are in `config.json`: paths, features, target, split sizes, cleaning steps,
model settings, tuning search spaces and thresholds. You can try a new setup without
changing any code. Copy the file, edit it and run
`python src/train.py --config my_config.json`.

### Why these models

| Model | Why it was chosen |
| --- | --- |
| Logistic Regression | A simple, explainable baseline: one weight per sensor. It is linear, so it shows how much is lost when the cut-off points found in the EDA are not modelled directly. Needs scaled inputs (`StandardScaler`). |
| Decision Tree | Splits on cut-offs such as "temperature > 90", which is exactly the pattern the EDA found. It can be read as if/else rules and needs no scaling. `max_depth` and `min_samples_leaf` limit overfitting. |
| Random Forest | Averages many trees, which reduces the overfitting of a single tree while keeping its cut-off splits. Comparing it with the Decision Tree shows what the averaging adds. |

All three use `class_weight="balanced"` by default, so the smaller "maintenance" class is not
ignored.

### Why recall is the main metric

- **A missed breakdown costs more than a false alarm.** Recall measures the share of real
  maintenance cases that the model catches, so models are ranked by recall.
- **Accuracy is not used alone.** With 80 % "no maintenance" rows, a useless model already
  reaches about 80 % accuracy.
- **Precision and F1 are reported too,** so that a model cannot win just by raising an alarm
  on every reading.
- **Tuning uses average precision** for the tree models, which scores the predicted
  probabilities across all thresholds. The decision threshold is then chosen separately in
  the threshold check. Logistic Regression is tuned on F1.
- **Expected range:** sensor-only models should reach about 41–45 % recall at threshold 0.5
  (EDA finding 7). A much higher score would point to data leakage.

### Results

Test-set results from the latest saved run (`outputs/model_comparison.csv`, about 20,000
test readings):

| Model | Recall | Precision | F1 | Accuracy | False alarms | Missed | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.620 | 0.298 | 0.402 | 0.633 | 5,820 | 1,512 | 0.50 |
| Random Forest | 0.536 | 0.476 | 0.504 | 0.790 | 2,350 | 1,849 | 0.40 |
| Decision Tree | 0.418 | 0.855 | 0.562 | 0.870 | 282 | 2,317 | 0.50 |

- **Logistic Regression** has the highest recall, but it gets it by raising many alarms:
  more than 2 of every 3 alerts are false.
- **Decision Tree** is the most precise: 85 % of its alerts are correct. It catches the cases
  the sensors can explain (above 90 °C or 80 mm/s), which matches the ~45 % limit from the EDA.
- **Random Forest** is in between. A lower threshold (0.4) trades some precision for higher
  recall.

The best choice depends on how costly a false alarm is compared with a missed breakdown.
Each model's threshold can be changed in `config.json`. To catch clearly more breakdowns,
the EDA suggests that more or better sensors are needed, not a different model.

## Running in Docker

Run these commands from the project folder. In PowerShell, use `${PWD}` instead of `$(pwd)`.

### EDA notebook (`Dockerfile`)

Build the image:

```sh
docker build -t machine-eda .
```

**Open it in JupyterLab** at <http://localhost:8888>:

```sh
docker run --rm -p 127.0.0.1:8888:8888 machine-eda
```

Changes made inside the container are lost when it stops. To edit the real `eda.ipynb` on
your machine instead, mount the folder:

```sh
docker run --rm -p 127.0.0.1:8888:8888 -v "$(pwd):/app" machine-eda
```

**Run it headless** and save the executed notebook to `output/eda.ipynb`:

```sh
docker run --rm -v "$(pwd)/output:/app/output" machine-eda \
  jupyter nbconvert --to notebook --execute eda.ipynb --output-dir output
```

Use `--to html` instead of `--to notebook` for a readable HTML report.

### Training and evaluation (`Dockerfile.train`)

This image is only for the Task 2 pipeline (no Jupyter). Running it trains, evaluates and
compares the models, and any extra arguments are passed on to `train.py`:

```sh
docker build -f Dockerfile.train -t machine-train .
docker run --rm -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/saved_model:/app/saved_model" machine-train
docker run --rm -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/saved_model:/app/saved_model" machine-train --tune
```

The `-v` options copy the result CSVs to `outputs/` and the fitted models to `saved_model/` on
your machine. To use another config, mount it and pass it on:

```sh
docker run --rm -v "$(pwd)/my_config.json:/app/my_config.json" machine-train --config my_config.json
```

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

`README.md`, `config.json` and `requirements.txt` are shared: the team updates them together
as each feature is added to the project.
