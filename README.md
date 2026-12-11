# AI Solution Development Project

We use sensor readings to predict whether a machine needs maintenance (`maintenance_required` = 1),
so the maintenance team can be alerted before something breaks.

There are three parts:

- **Task 1** (`eda.ipynb`) explores and cleans the data, and works out which sensors are worth using.
- **Task 2** (`src/`) is the machine learning pipeline. It loads the data through SQLite, cleans and
  splits it, then trains, tunes and compares three models.
- **AI alerts** (`ai_alerts.ipynb`) is an extra. A local language model, run through Ollama, turns
  the model's predictions into plain-English alerts for the maintenance team.

All three can run in Docker.

## Project layout

```
.
├── data/
│   └── proj_machine_readings.csv   # raw data, 100,000 readings
├── eda.ipynb                       # Task 1
├── ai_alerts.ipynb                 # AI alerts with Ollama
├── src/
│   ├── pipeline.py                 # load (CSV -> SQLite), clean, split by time
│   ├── train.py                    # tune, pick a threshold, train and score each model
│   ├── evaluate.py                 # scores and the comparison table
│   └── models/
│       ├── randomforest.py
│       ├── logisticregression.py
│       └── decisiontree.py
├── config.json                     # every pipeline and model setting
├── run.sh                          # shortcut for src/train.py
├── requirements.txt
├── Dockerfile                      # notebook image (JupyterLab)
├── Dockerfile.train                # training image
├── outputs/                        # result CSVs (created when you run the pipeline)
└── saved_model/                    # fitted models (created when you run the pipeline)
```

`data/machine_readings.db` is built from the CSV the first time the pipeline runs.

## What the EDA found

The full reasoning is in `eda.ipynb`. Sections 9 and 10 summarise it.

1. The data is in good shape: no duplicates, correct types, and one reading a minute from 50 machines
   between 1 Jan and 11 Mar 2025.
2. Only 19.7 % of readings need maintenance. A model that always says "no" would be 80 % accurate, so
   accuracy on its own tells us very little.
3. We fixed two problems:
   - 6.7 % of vibration readings were negative. They look like normal readings with a stray minus
     sign (the anomaly flag treats -85 the same as +85), so we take the absolute value.
   - 14 % of temperatures are missing, at random. We fill them with the median (75 °C) and add a
     `temperature_missing` column, because those rows need maintenance more often than real
     readings around 75 °C.
4. We kept the outliers. The very high temperatures are real, and every one of them needs maintenance.
5. The target is built from other columns: maintenance is needed when there is an anomaly, the
   machine has failed, or it has under 20 hours of life left. Those columns (`anomaly_flag`,
   `downtime_risk`, `predicted_remaining_life`, `machine_status`, `failure_type`) would give the answer
   away, so the models never see them.
6. Only temperature and vibration matter. Every reading above 90 °C or 80 mm/s needs maintenance.
   Humidity, pressure, energy use, the machine and the time of day make no difference, and a reading
   tells you nothing about that machine's next one. So each reading is judged on its own.
7. The sensors can only explain about 45 % of maintenance cases. The rest come from failures and low
   remaining life, which don't show up in the sensor values. This caps the recall of any model that
   only uses sensors.

## Running the pipeline

```sh
pip install -r requirements.txt   # first time only, if you're not using Docker
bash run.sh                       # train and compare the models (same as python src/train.py)
bash run.sh --tune                # search for better settings first
```

On Windows without bash, run `python src/train.py` (add `--tune` to tune first).

Here's what happens:

1. `pipeline.py` loads the readings from SQLite, applies the two fixes above and keeps only the sensor
   columns. It then splits by time: the oldest 80 % for training and the newest 20 % for testing,
   which mirrors how the model would be used for real.
2. `train.py` handles each model in `src/models/`. With `--tune` it first searches for better settings
   using time-ordered cross-validation on the training data and saves every result to
   `outputs/<model>_tuning_results.csv`. It then picks a decision threshold on the newest slice of
   the training data, so the test set stays untouched (more on this below). Finally it trains on
   all the training data and scores the model on the test set.
3. `evaluate.py` puts all the models in one table, fewest false alarms first, saved to
   `outputs/model_comparison.csv`. All three fitted models are saved to `saved_model/`.

Each model is an sklearn `Pipeline`, so the imputer (and the scaler for Logistic Regression) only
learns from the training data.

You can also run the pieces on their own:

- `python src/pipeline.py` checks the data step.
- `python src/models/logisticregression.py` shows cross-validation scores, tuning and coefficients.
- `python src/models/decisiontree.py` shows cross-validation scores, tuning, feature importances and
  the tree's rules.

### Settings

Everything you might want to change is in `config.json`: file paths, features, the split, cleaning
steps, model settings, search spaces and the recall target used to pick thresholds. To try a different setup, copy the file, edit
it and run `python src/train.py --config my_config.json`.

### The models

| Model | Why we use it |
| --- | --- |
| Logistic Regression | A simple model with one weight per column, so it's easy to explain. Being linear, it can't learn a sudden jump at 90 °C or 80 mm/s, so we give it two extra yes/no columns for those cut-offs (`cutoff_features` in `config.json`). Without them it needed about twice as many false alarms for the same recall. It needs scaled inputs. |
| Decision Tree | Splits on rules like "temperature > 90", which is exactly the pattern in the data. Easy to read as if/else rules. `max_depth` and `min_samples_leaf` stop it overfitting. |
| Random Forest | Averages many trees, which smooths out a single tree's mistakes. Comparing it with the Decision Tree shows what that averaging buys us. |

All three use `class_weight="balanced"` so the smaller "maintenance" class isn't ignored.

### How we score them

Recall comes first, because a missed breakdown costs more than a false alarm. We also report
precision and F1, otherwise a model could score perfect recall by flagging every reading. Accuracy
is shown but never used on its own.

All three models are tuned on average precision, which looks at how well the predicted chances rank
the readings rather than at a single threshold.

The threshold is chosen afterwards, the same way for every model: the highest threshold that still
catches 55 % of maintenance cases on the validation slice (`recall_target` in `config.json`). A
higher threshold means fewer alarms, so each model reaches that recall with as few false alarms as
it can. Because they all end up at about the same recall, the comparison comes down to how many
false alarms each one needs. Comparing them at different thresholds would mostly show which model
flags the most readings.

Given finding 7, a sensor-only model shouldn't catch much more than 41–45 % of cases without a lot of
false alarms. A result well above that with high precision would suggest data leakage.

### Results

Test-set results (about 20,000 readings) from `bash run.sh` with the settings in `config.json`:

| Model | Recall | Precision | F1 | Accuracy | False alarms | Missed | Threshold |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.540 | 0.470 | 0.502 | 0.787 | 2,421 | 1,833 | 0.367 |
| Random Forest | 0.551 | 0.442 | 0.490 | 0.772 | 2,769 | 1,789 | 0.384 |
| Decision Tree | 0.546 | 0.370 | 0.441 | 0.724 | 3,706 | 1,808 | 0.474 |

All three catch about 55 % of maintenance cases, so the real difference is the false alarms.
Logistic Regression needs the fewest (2,421) and Random Forest is close behind. The single Decision
Tree needs about 1,000 more than the other two for the same recall.

Before the cut-off columns were added, Logistic Regression was the weakest model, and it only had
the highest recall because it raised 5,820 false alarms. Its weights now show why it works: almost
all of the weight sits on "temperature above 90" and "vibration above 80", with a little on
`temperature_missing`.

There's a hard limit here. The rule "temperature above 90 or vibration above 80" on its own catches
about 40 % of cases with no false alarms at all, and every model matches that. Each extra case
beyond it costs roughly four to five false alarms, because the remaining cases look just like
normal readings. You can move `recall_target` up or down in `config.json` depending on how much a
false alarm costs, but to catch a lot more breakdowns you'd need more or better sensors, not a
different model.

## AI alerts with Ollama

`ai_alerts.ipynb` turns the model's predictions into short alerts a technician can act on, for example:

> Priority: HIGH. Machine 23 is experiencing high vibration at 82.0 mm/s … in the past data, every
> reading above 80 mm/s needed maintenance.

The machine learning model still makes every decision. The language model only words it, using
facts the notebook builds in code: sensor values, which cut-offs were crossed, the main reasons
behind the model's score, and a priority set by a fixed rule. The notebook then checks each alert
for invented numbers and missing reasons. It also has a small question-and-answer section that
only uses this README's findings and the latest results. Everything runs locally through
[Ollama](https://ollama.com), so no data leaves the computer.

To set it up once:

```sh
winget install Ollama.Ollama      # or download it from ollama.com (macOS/Linux too)
ollama pull llama3.1:8b           # about 5 GB
pip install -r requirements.txt   # includes the ollama Python package
```

Then open `ai_alerts.ipynb` and run all cells, with the Ollama app running. The model name and
settings are under `ai_assistant` in `config.json`. Run `python src/train.py` first if you want the
question-and-answer section to see the latest results table.

## Docker

Run these from the project folder. In PowerShell, use `${PWD}` instead of `$(pwd)`.

### EDA notebook

```sh
docker build -t machine-eda .
docker run --rm -p 127.0.0.1:8888:8888 machine-eda
```

Then open <http://localhost:8888>. Changes made inside the container are lost when it stops, so
mount the folder if you want to edit your own copy of `eda.ipynb`:

```sh
docker run --rm -p 127.0.0.1:8888:8888 -v "$(pwd):/app" machine-eda
```

To run the notebook without opening Jupyter and save the result to `output/eda.ipynb`:

```sh
docker run --rm -v "$(pwd)/output:/app/output" machine-eda \
  jupyter nbconvert --to notebook --execute eda.ipynb --output-dir output
```

Swap `--to notebook` for `--to html` to get an HTML report instead.

The same image includes `ai_alerts.ipynb`. Ollama keeps running on your computer, not in the
container, so tell the container where to find it:

```sh
docker run --rm -p 127.0.0.1:8888:8888 -e OLLAMA_HOST=http://host.docker.internal:11434 machine-eda
```

On Linux, also add `--add-host=host.docker.internal:host-gateway`, and start Ollama with
`OLLAMA_HOST=0.0.0.0` so it accepts connections from the container.

### Training

This image just runs the pipeline. Anything you add after the image name is passed to `train.py`:

```sh
docker build -f Dockerfile.train -t machine-train .
docker run --rm -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/saved_model:/app/saved_model" machine-train
docker run --rm -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/saved_model:/app/saved_model" machine-train --tune
```

The `-v` options copy the results and fitted models back to your machine. To use a different config,
mount it and pass it in:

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
| `src/train.py` | Dennis |
| `src/evaluate.py` | Dennis |
| `src/models/logisticregression.py` | Chloe |
| `src/models/randomforest.py` | Dennis |
| `eda.ipynb` | Dennis & Chloe |
| `ai_alerts.ipynb` | Dennis |

`README.md`, `config.json` and `requirements.txt` are shared, and the whole team updates them as the
project grows.
