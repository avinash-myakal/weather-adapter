# Use Debian-based Python image (apt available)
FROM python:3.11-bullseye

# ---- System packages (R, compilers, and libs for CRAN + netCDF) ----
# - r-base, r-base-dev: R itself and headers (for rpy2 and building CRAN pkgs)
# - build-essential, gfortran: toolchain incl. Fortran (BLAS/LAPACK users)
# - libgsl-dev: GNU Scientific Library (provides gsl-config for CRAN 'gsl')
# - libopenblas-dev liblapack-dev: BLAS/LAPACK for numerical CRAN pkgs
# - libnetcdf-dev: required by netCDF4/xarray when using system libs
# - libgdal-dev: (kept from earlier; harmless and often useful for geo stacks)
# - libssl-dev libcurl4-openssl-dev libxml2-dev: common CRAN build deps
# - pkg-config: helps CRAN configure find libs
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      r-base r-base-dev build-essential gfortran pkg-config \
      libgsl-dev libopenblas-dev liblapack-dev \
      libnetcdf-dev libgdal-dev \
      libssl-dev libcurl4-openssl-dev libxml2-dev && \
    rm -rf /var/lib/apt/lists/*

# ---- Install CRAN packages (explicit deps + MBC) ----
# Installing gsl/energy/FNN/Rcpp first makes MBC install reliably.
RUN R -q -e "install.packages(c('Rcpp','gsl','FNN','energy'), repos='https://cloud.r-project.org')" && \
    R -q -e "install.packages('MBC', repos='https://cloud.r-project.org')" && \
    R -q -e "library(MBC); sessionInfo()"

# ---- rpy2 env so Python can find R ----
ENV R_HOME=/usr/lib/R \
    R_LIBS_USER=/usr/local/lib/R/site-library \
    PATH=/usr/lib/R/bin:$PATH \
    RPY2_CFFI_MODE=ABI

# Workdir
WORKDIR /app

# ---- Copy your code ----
# (You renamed the model file, so COPY that name.)
COPY mm_final_weather_model.py .
COPY weather_adapter.py .

# ---- Python deps ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Expose adapter port
EXPOSE 8000

# Start the adapter
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "weather_adapter:app"]

