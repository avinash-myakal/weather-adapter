# =========================
# File: mbcn_worker.R
# =========================
#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(optparse)
  library(data.table)
  library(MBC)
})

opt_list <- list(
  make_option("--oc", type="character", help="CSV path: obs panel (timestamp,tas,hurs,ps,sfcWind)"),
  make_option("--mc", type="character", help="CSV path: model hist panel"),
  make_option("--mp", type="character", help="CSV path: model proj panel"),
  make_option("--iter-max", type="integer", default=30, help="MBCn iterations"),
  make_option("--out-c", type="character", help="Output CSV for corrected historical"),
  make_option("--out-p", type="character", help="Output CSV for corrected projected")
)

opt <- parse_args(OptionParser(option_list = opt_list))
req <- function(x, nm) if (is.null(x)) stop(paste("Missing", nm)) else x

# NOTE: options with hyphens must be accessed with backticks
oc_path <- req(opt$oc, "--oc")
mc_path <- req(opt$mc, "--mc")
mp_path <- req(opt$mp, "--mp")
out_c   <- req(opt$`out-c`, "--out-c")
out_p   <- req(opt$`out-p`, "--out-p")
iter    <- as.integer(opt$`iter-max`)

read_panel <- function(p) {
  dt <- fread(p)
  if (!"timestamp" %in% names(dt)) stop(paste("No timestamp in", p))
  need <- c("tas","hurs","ps","sfcWind")
  miss <- setdiff(need, names(dt))
  if (length(miss)) stop(paste("Missing columns in", p, ":", paste(miss, collapse=", ")))
  for (nm in need) dt[[nm]] <- as.numeric(dt[[nm]])
  dt[, timestamp := as.POSIXct(timestamp, tz="UTC")]
  setkey(dt, timestamp)
  dt[, .(timestamp, tas, hurs, ps, sfcWind)]
}

oc <- read_panel(oc_path)
mc <- read_panel(mc_path)
mp <- read_panel(mp_path)

oc_mat <- as.matrix(oc[, .(tas,hurs,ps,sfcWind)])
mc_mat <- as.matrix(mc[, .(tas,hurs,ps,sfcWind)])
mp_mat <- as.matrix(mp[, .(tas,hurs,ps,sfcWind)])

fit <- try(MBCn(o.c = oc_mat, m.c = mc_mat, m.p = mp_mat,
                iter = iter, ratio.seq = c(FALSE,FALSE,FALSE,FALSE), silent = TRUE),
           silent = TRUE)
if (inherits(fit, "try-error")) stop(as.character(fit))

mhat_c <- as.data.table(fit[["mhat.c"]])
mhat_p <- as.data.table(fit[["mhat.p"]])
setnames(mhat_c, c("tas","hurs","ps","sfcWind"))
setnames(mhat_p, c("tas","hurs","ps","sfcWind"))

n_c <- min(nrow(mhat_c), nrow(mc))
n_p <- min(nrow(mhat_p), nrow(mp))
out_c_dt <- data.table(timestamp = mc$timestamp[seq_len(n_c)], mhat_c[seq_len(n_c)])
out_p_dt <- data.table(timestamp = mp$timestamp[seq_len(n_p)], mhat_p[seq_len(n_p)])

fwrite(out_c_dt, out_c)
fwrite(out_p_dt, out_p)
