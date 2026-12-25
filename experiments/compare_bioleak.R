# Run bioLeak on the datasets written by compare_bioleak.py. Usage:
#   Rscript compare_bioleak.R <data dir> <R library with bioLeak> <out.csv>
args <- commandArgs(TRUE); D <- args[1]
.libPaths(c(args[2], .libPaths()))
suppressPackageStartupMessages({library(bioLeak); library(rsample)})

load_ds <- function(seed, pipeline) {
  meta <- read.csv(file.path(D, paste0(seed, "_meta.csv"))); n <- nrow(meta)
  file <- file.path(D, paste0(seed, "_", pipeline, ".bin"))
  X <- matrix(readBin(file, "numeric", n = file.size(file) / 4, size = 4), n)
  colnames(X) <- paste0("g", seq_len(ncol(X)))
  list(X = X, meta = data.frame(outcome = factor(meta$y, labels = c("ctrl", "case")), patient = meta$patient))
}

# Same model as kill_test.py: top-20 features by t-statistic, z-score, ridge logistic with C = 1.
ridge <- function(X, y, iters = 25) {
  Z <- cbind(1, X); pen <- diag(c(0, rep(1, ncol(X)))); b <- numeric(ncol(Z))
  for (i in seq_len(iters)) {
    p <- plogis(drop(Z %*% b))
    step <- solve(crossprod(Z, Z * (p * (1 - p))) + pen, crossprod(Z, y - p) - pen %*% b)
    b <- b + drop(step)
    if (max(abs(step)) < 1e-8) break
  }
  b
}
make_learner <- function(k) list(
  fit = function(x, y, task, weights, ...) {
    x <- as.matrix(x); y <- as.numeric(factor(y)) - 1; one <- y == 1
    m1 <- colMeans(x[one, , drop = FALSE]); m0 <- colMeans(x[!one, , drop = FALSE])
    ss <- colSums(sweep(x[one, , drop = FALSE], 2, m1)^2) + colSums(sweep(x[!one, , drop = FALSE], 2, m0)^2)
    keep <- order(-abs(m1 - m0) / sqrt(ss))[seq_len(min(k, ncol(x)))]
    mu <- colMeans(x[, keep]); s <- sqrt(colMeans(sweep(x[, keep], 2, mu)^2))
    list(keep = keep, mu = mu, s = s, b = ridge(scale(x[, keep], mu, s), y))
  },
  predict = function(object, newdata, task, ...) {
    x <- scale(as.matrix(newdata)[, object$keep], object$mu, object$s)
    plogis(drop(cbind(1, x) %*% object$b))
  })

audit_one <- function(seed, pipeline) {
  d <- load_ds(seed, pipeline)
  X <- d$X
  df <- cbind(d$meta, X)
  extra <- list()
  if (pipeline == "patient_overlap") {
    set.seed(seed)
    splits <- vfold_cv(df, v = 5, strata = outcome)
    attr(splits, "bioLeak_perm_mode") <- "subject_grouped"   # tell bioLeak about the patients
    extra$split_cols <- list(group = "patient")
  } else {
    splits <- make_split_plan(df, outcome = "outcome", mode = "subject_grouped", group = "patient",
                              v = 5, stratify = TRUE, seed = seed, progress = FALSE)
  }
  warned <- character()
  note <- function(w) { warned <<- c(warned, conditionMessage(w)); invokeRestart("muffleWarning") }
  t0 <- Sys.time()
  invisible(capture.output(suppressMessages(withCallingHandlers({
    fit <- do.call(fit_resample, c(list(df, outcome = "outcome", splits = splits, learner = "topk",
      custom_learners = list(topk = make_learner(20)), metrics = "auc",
      preprocess = list(normalize = list(method = "none")), refit = FALSE, seed = seed), extra))
    a <- audit_leakage(fit, metric = "auc", B = 20, perm_refit = TRUE, X_ref = as.data.frame(X), seed = seed)
  }, warning = note))))
  s <- a@info$perm_gap_summaries; s <- s[s$summary == "fold_mean", ]
  mv <- a@info$target_multivariate
  data.frame(seed, pipeline, real = s$metric_obs, null_mean = s$perm_mean, null_sd = s$perm_sd, p = s$p_value,
    # deadsalmon's rule applied to bioLeak's own null scores
    null_above_chance = s$perm_mean - qt(.95, 19) * s$perm_sd / sqrt(20) > 0.5,
    target_flags = sum(a@target_assoc$flag %in% TRUE), duplicates = nrow(a@duplicates),
    multivariate_p = if (is.data.frame(mv) && "p_value" %in% names(mv)) mv$p_value[1] else NA,
    scheme = a@info$perm_scheme, folds = a@info$perm_folds,
    secs = round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1),
    warnings = paste(unique(substr(warned, 1, 160)), collapse = " | "))
}

jobs <- do.call(rbind, lapply(c("clean", "patient_overlap", "selection_leak", "genuine_signal"), function(p)
  data.frame(seed = as.integer(sub("_.*", "", list.files(D, paste0("_", p, "\\.bin$")))), pipeline = p)))
rows <- parallel::mclapply(seq_len(nrow(jobs)), function(i) tryCatch(audit_one(jobs$seed[i], jobs$pipeline[i]),
  error = function(e) data.frame(seed = jobs$seed[i], pipeline = jobs$pipeline[i], error = conditionMessage(e))),
  mc.cores = 6, mc.preschedule = FALSE)
failed <- Filter(function(r) "error" %in% names(r), rows)
if (length(failed)) print(unique(do.call(rbind, failed)[, c("pipeline", "error")]))
rows <- do.call(rbind, Filter(function(r) !"error" %in% names(r), rows))
write.csv(rows, args[3], row.names = FALSE)
{
  for (p in unique(rows$pipeline)) { r <- rows[rows$pipeline == p, ]
    cat(sprintf("%-16s n=%d real %.3f null %.3f | p<=.05 %3.0f%% | null above chance %3.0f%% | target flags %3.0f%% | multivariate p<=.05 %3.0f%% | duplicates %3.0f%% | %s/%s | %.0fs\n",
      p, nrow(r), mean(r$real), mean(r$null_mean), 100*mean(r$p <= .05), 100*mean(r$null_above_chance),
      100*mean(r$target_flags > 0), 100*mean(r$multivariate_p <= .05), 100*mean(r$duplicates > 0), r$scheme[1], r$folds[1], mean(r$secs))) }
}
