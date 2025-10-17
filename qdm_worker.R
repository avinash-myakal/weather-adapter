# ============================================
# File: qdm_worker.R
# Place next to final_weather_model.py
# ============================================
#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(optparse)
  library(data.table)
  library(MBC)
})

# ---- CLI ----
opt_list <- list(
  make_option("--hist", type="character", help="CSV path: historical model series (timestamp,value)"),
  make_option("--fut",  type="character", help="CSV path: future model series (timestamp,value)"),
  make_option("--obs",  type="character", help="CSV path: observed series (timestamp,value)"),
  make_option("--ratio", type="character", default="false", help="true=multiplicative QDM, false=additive"),
  make_option("--out-h", type="character", help="Output CSV for corrected historical (timestamp,value)"),
  make_option("--out-p", type="character", help="Output CSV for corrected future (timestamp,value)")
)
opt <- parse_args(OptionParser(option_list = opt_list))

req <- function(x, nm) if (is.null(x)) stop(paste("Missing", nm)) else x
x_path <- req(opt$hist,  "--hist")
z_path <- req(opt$fut,   "--fut")
y_path <- req(opt$obs,   "--obs")
out_h  <- req(opt$`out-h`, "--out-h")
out_p  <- req(opt$`out-p`, "--out-p")
ratio  <- tolower(opt$ratio) %in% c("true","1","yes","y")

# ---- IO helpers ----
read_series <- function(p) {
  dt <- fread(p)
  if (!all(c("timestamp","value") %in% names(dt))) {
    stop(paste("CSV must have 'timestamp,value' columns:", p))
  }
  # Keep order; timestamps only used to echo back
  dt[, value := as.numeric(value)]
  dt[, timestamp := as.POSIXct(timestamp, tz="UTC")]
  dt
}

write_series <- function(dt, p) {
  # dt: data.table(timestamp,value)
  fwrite(dt[, .(timestamp, value)], p)
}

X <- read_series(x_path)  # historical model, calibration domain
Z <- read_series(z_path)  # future model, projection domain
Y <- read_series(y_path)  # observations, calibration domain

# ---- Align calibration domain (by intersection of timestamps) ----
idx <- intersect(X$timestamp, Y$timestamp)
Xc <- X[timestamp %in% idx]
Yc <- Y[timestamp %in% idx]

# If not enough calibration points, write passthrough and exit gracefully
if (nrow(Xc) < 2 || nrow(Yc) < 2) {
  # passthrough: hist on Xc (or empty), fut on Z
  write_series(Xc[, .(timestamp, value)], out_h)
  write_series(Z[, .(timestamp, value)], out_p)
  quit(status = 0, save = "no")
}

# ---- Run QDM ----
fit <- try(QDM(o.c = as.numeric(Yc$value),
               m.c = as.numeric(Xc$value),
               m.p = as.numeric(Z$value),
               ratio = ratio, trace = 0),
           silent = TRUE)

if (inherits(fit, "try-error")) {
  # Conservative failure: passthrough
  write_series(Xc[, .(timestamp, value)], out_h)
  write_series(Z[, .(timestamp, value)], out_p)
  quit(status = 0, save = "no")
}

# ---- Collect outputs ----
mhat_c <- as.numeric(fit[["mhat.c"]])
mhat_p <- as.numeric(fit[["mhat.p"]])

# Historical: length matches Xc; echo timestamps of Xc
out_hist <- data.table(timestamp = Xc$timestamp, value = mhat_c)
# Future: length matches Z; echo timestamps of Z
out_fut  <- data.table(timestamp = Z$timestamp,  value = mhat_p)

# ---- Write ----
write_series(out_hist, out_h)
write_series(out_fut,  out_p)
