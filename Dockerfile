# Container for the EDA notebook (eda.ipynb) and the Task 2 model pipeline (run.sh).
# The notebook was written on Python 3.13, so the image uses the same version.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install the pinned EDA libraries first so this layer is cached
# when only the notebook or data change.
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && pip install jupyterlab nbconvert

# Run as a non-root user.
RUN useradd --create-home --uid 1000 analyst
COPY --chown=analyst:analyst eda.ipynb ai_alerts.ipynb README.md config.json run.sh ./
COPY --chown=analyst:analyst data/ ./data/
COPY --chown=analyst:analyst src/ ./src/
# Folders the pipeline writes to: result CSVs (outputs) and fitted models (saved_model).
RUN mkdir -p output outputs saved_model \
    && chown analyst:analyst output outputs saved_model
USER analyst

EXPOSE 8888

# Default: open the notebook in JupyterLab at http://localhost:8888
# (no token, so only publish the port on your own machine).
# To run it headless, or to run the model pipeline instead, see README.md.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--ServerApp.token=", "--ServerApp.password=", "--notebook-dir=/app"]
