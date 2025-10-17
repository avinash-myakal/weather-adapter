# =========================
# Dockerfile  (full)
# =========================
FROM python:3.11-slim

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Gunicorn: log to stdout/stderr and capture worker output
    GUNICORN_CMD_ARGS="--access-logfile - --error-logfile - --capture-output --log-level info" \
    # Default service binding
    ADAPTER_HOST=0.0.0.0 \
    ADAPTER_PORT=8000

# System deps for scientific stack + R + MBC deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    r-base r-base-dev \
    build-essential gfortran \
    libgsl-dev \
    libcurl4-openssl-dev libxml2-dev libssl-dev \
    libnetcdf-dev libhdf5-dev \
    ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

# Install R packages needed by mbcn_worker.R & qdm_worker.R
# (Install dependencies explicitly so MBC can compile cleanly)
RUN R -q -e "options(repos=c(CRAN='https://cloud.r-project.org')); \
             install.packages(c('Rcpp','gsl','FNN','energy','data.table','optparse')); \
             install.packages('MBC'); \
             if (!requireNamespace('MBC', quietly=TRUE)) stop('R package MBC failed to install'); \
             cat('MBC version:', as.character(packageVersion('MBC')), '\n')"

WORKDIR /app

# Python deps
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# App code (Python + R workers)
COPY weather_adapter.py /app/weather_adapter.py
COPY final_weather_model.py /app/final_weather_model.py
COPY mbcn_worker.R /app/mbcn_worker.R
COPY qdm_worker.R  /app/qdm_worker.R

EXPOSE 8000

# Run with gunicorn, serving Flask app object `app` in weather_adapter.py
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--worker-class", "gthread", "--threads", "8", "weather_adapter:app"]
