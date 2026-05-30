# Clear workspace
rm(list = ls())

# Load library
library(dplyr)
library(tidyr)
library(MASS)
library(pROC)
library(ggplot2)
library(patchwork)
library(doParallel)
library(foreach)

# Load data
cohort1_other_features <- read.csv("cohort1_DiffWalk_exclude0last_otherfeatures.csv")
cohort1_MIMS <- read.csv("cohort1_DiffWalk_exclude0last_dailyPA.csv")
cohort2_other_features <- read.csv("cohort2_LowFunction_exclude0last_otherfeatures.csv")
cohort2_MIMS <- read.csv("cohort2_LowFunction_exclude0last_dailyPA.csv")

## Data Pre-processing -------------------------------------------------------------------------------------
cohort1_other_features <- cohort1_other_features %>%
  mutate(
    # standardize selected numeric PAQ‐variables
    across(.cols = c(PAQ610, PAQ625, PAQ640, PAQ655, PAQ670),
           .fns  = ~ as.numeric(scale(.)), .names = "{.col}"),
    # convert selected integer covariates to factors
    across(.cols = c(RIDAGEYR, RIDRETH1, DMDEDUC2, DMDMARTL, INDHHIN2,
                     MCQ365A, MCQ365B, MCQ370A, MCQ370B),
           .fns  = as.factor, .names = "{.col}")
  )

cohort1_MIMS <- cohort1_MIMS %>%
  mutate(
    # PAXMTSD: log-transform then z-standardize
    PAXMTSD = as.numeric(scale(log(PAXMTSD))),
    # PAXWWMD, PAXSWMD: z-standardize only
    across(.cols = c(PAXWWMD, PAXSWMD),
           .fns  = ~ as.numeric(scale(.)), .names = "{.col}")
  )

cohort2_other_features <- cohort2_other_features %>%
  mutate(
    # standardize selected numeric PAQ‐variables
    across(.cols = c(PAQ610, PAQ625, PAQ640, PAQ655, PAQ670),
           .fns  = ~ as.numeric(scale(.)), .names = "{.col}"),
    # convert selected integer covariates to factors
    across(.cols = c(RIDAGEYR, RIDRETH1, DMDEDUC2, DMDMARTL, INDHHIN2,
                     MCQ365A, MCQ365B, MCQ370A, MCQ370B),
           .fns  = as.factor, .names = "{.col}")
  )

cohort2_MIMS <- cohort2_MIMS %>%
  mutate(
    # PAXMTSD: log-transform then z-standardize
    PAXMTSD = as.numeric(scale(log(PAXMTSD))),
    # PAXWWMD, PAXSWMD: z-standardize only
    across(.cols = c(PAXWWMD, PAXSWMD),
           .fns  = ~ as.numeric(scale(.)), .names = "{.col}")
  )


## Method 2 ------------------------------------------------------------------------------------------------
metrics <- function(test_label, test_vector){
  cont <- table(test_label, test_vector)
  recall <- ifelse(ncol(cont) > 1, cont[2, 2]/sum(cont[2, ]), 0)
  prec <- ifelse(ncol(cont) > 1, cont[2, 2]/sum(cont[, 2]), 0)
  return(c(
    acc = sum(diag(cont))/length(test_label),
    recall = recall,
    prec = prec,
    f1 = ifelse(recall + prec > 0, 2/(1/recall + 1/prec), 0)
  ))
}

compute_xtilde_fullCvV <- function(
    daily_df, person_info, train_ids,
    x_vars, Z_names
) {
  stopifnot(requireNamespace("dplyr", quietly = TRUE))
  stopifnot(requireNamespace("MASS", quietly = TRUE))
  
  # -------------------------
  # 0) SEQN type match
  # -------------------------
  daily_df    <- daily_df    %>% dplyr::mutate(SEQN = as.character(SEQN))
  person_info <- person_info %>% dplyr::mutate(SEQN = as.character(SEQN))
  train_ids   <- as.character(train_ids)
  
  # -------------------------
  # 1) Train data: variance components for X
  # -------------------------
  daily_tr <- dplyr::filter(daily_df, SEQN %in% train_ids)
  
  xbar_tr <- daily_tr %>%
    dplyr::group_by(SEQN) %>%
    dplyr::summarise(
      n_g = dplyr::n(),
      dplyr::across(dplyr::all_of(x_vars), ~ mean(.x, na.rm = TRUE)),
      .groups = "drop"
    )
  
  G_tr <- nrow(xbar_tr)
  N_tr <- nrow(daily_tr)
  
  bar_tr_mat <- as.matrix(xbar_tr[, x_vars, drop = FALSE])
  mu_xi <- colMeans(bar_tr_mat)
  
  # Between-person component
  SSA <- Reduce(`+`, lapply(seq_len(G_tr), function(i) {
    d_i <- bar_tr_mat[i, ] - mu_xi
    n_i <- xbar_tr$n_g[i]
    n_i * (d_i %*% t(d_i))
  }))
  MSA <- SSA / (G_tr - 1)
  
  # Within-person component
  SSE <- Reduce(`+`, lapply(split(daily_tr, daily_tr$SEQN), function(dd) {
    xi_i <- colMeans(dd[, x_vars, drop = FALSE], na.rm = TRUE)
    mat  <- as.matrix(dd[, x_vars, drop = FALSE]) -
      matrix(xi_i, nrow(dd), length(xi_i), byrow = TRUE)
    t(mat) %*% mat
  }))
  MSE <- SSE / (N_tr - G_tr)
  
  n_bar <- mean(xbar_tr$n_g)
  Sigma_xi <- (MSA - MSE) / n_bar
  Sigma_vv <- MSE
  
  Sigma_xi <- (Sigma_xi + t(Sigma_xi)) / 2
  Sigma_vv <- (Sigma_vv + t(Sigma_vv)) / 2
  
  # -------------------------
  # 2) Z matrices on train
  # -------------------------
  info_tr <- dplyr::filter(person_info, SEQN %in% train_ids)
  df_tr_Zx <- xbar_tr %>% dplyr::inner_join(info_tr, by = "SEQN")
  
  Z_tr <- model.matrix(~ . - 1, data = df_tr_Zx[, Z_names, drop = FALSE])
  mu_Z <- colMeans(Z_tr)
  
  Sigma_Z   <- stats::cov(Z_tr)               # q x q
  Sigma_xiZ <- stats::cov(bar_tr_mat, Z_tr)   # p x q
  
  Sigma_Z <- (Sigma_Z + t(Sigma_Z)) / 2
  Sigma_Z_inv <- MASS::ginv(Sigma_Z)
  
  p <- length(x_vars)
  q <- ncol(Z_tr)
  I_p <- diag(p)
  
  # P = Σ_{ξZ} Σ_{ZZ}^{-1} Σ_{Zξ}
  P_mat <- Sigma_xiZ %*% Sigma_Z_inv %*% t(Sigma_xiZ)
  
  # -------------------------
  # 3) Build xbar_all and Z_all
  # -------------------------
  xbar_all <- daily_df %>%
    dplyr::group_by(SEQN) %>%
    dplyr::summarise(
      n_g = dplyr::n(),
      dplyr::across(dplyr::all_of(x_vars), ~ mean(.x, na.rm = TRUE)),
      .groups = "drop"
    )
  
  df_all <- xbar_all %>% dplyr::inner_join(person_info, by = "SEQN")
  
  n_all <- df_all$n_g
  bar_all_mat <- as.matrix(df_all[, x_vars, drop = FALSE])
  Z_all <- model.matrix(~ . - 1, data = df_all[, Z_names, drop = FALSE])
  
  dx_all <- bar_all_mat - matrix(mu_xi, nrow(bar_all_mat), length(mu_xi), byrow = TRUE)
  dz_all <- Z_all       - matrix(mu_Z,  nrow(Z_all),       length(mu_Z),  byrow = TRUE)
  
  # -------------------------
  # 4) Compute W_i1, W_i2, and x_tilde
  # -------------------------
  xtilde <- matrix(NA_real_, nrow(df_all), p)
  colnames(xtilde) <- paste0("x_tilde_", x_vars)
  
  for (i in seq_len(nrow(df_all))) {
    gi <- n_all[i]
    
    A_i <- Sigma_xi + Sigma_vv / gi - P_mat
    B_i <- Sigma_xi - P_mat
    
    W1_i <- MASS::ginv(A_i) %*% B_i                     # p x p
    W2_i <- Sigma_Z_inv %*% t(Sigma_xiZ) %*% (I_p - W1_i)   # q x p
    
    mu_vec   <- matrix(mu_xi, nrow = p)
    xbar_vec <- matrix(bar_all_mat[i, ], nrow = p)
    dz_vec   <- matrix(dz_all[i, ], nrow = q)
    
    xtilde[i, ] <- as.numeric((I_p - W1_i) %*% mu_vec + W1_i %*% xbar_vec + t(W2_i) %*% dz_vec)
  }
  
  list(
    df_all    = dplyr::bind_cols(df_all, as.data.frame(xtilde)),
    Sigma_xi  = Sigma_xi,
    Sigma_vv  = Sigma_vv,
    Sigma_Z   = Sigma_Z,
    Sigma_xiZ = Sigma_xiZ,
    mu_xi     = mu_xi,
    mu_Z      = mu_Z,
    x_vars    = x_vars,
    Z_names   = Z_names
  )
}

eval_CvV <- function(daily_df, person_info, response_var,
                     train_frac = 0.8, seed) {
  set.seed(seed)
  
  daily_df <- daily_df %>% mutate(SEQN = as.character(SEQN))
  person_info <- person_info %>% mutate(SEQN = as.character(SEQN))
  
  if (!(response_var %in% names(person_info))) {
    stop("response_var not found in person_info: ", response_var)
  }
  
  x_vars  <- setdiff(names(daily_df), c("SEQN", "PAXUMD"))
  Z_names <- c("PAQ610", "PAQ625", "PAQ640", "PAQ655", "PAQ670",
               "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "DMDMARTL", "INDHHIN2",
               "MCQ365A", "MCQ365B", "MCQ370A", "MCQ370B")
  
  # -----------------------------
  # 1) Day count + strata
  # -----------------------------
  day_count <- daily_df %>%
    count(SEQN, name = "n_days")
  
  df_strata <- person_info %>%
    dplyr::select(SEQN, all_of(response_var)) %>%
    inner_join(day_count, by = "SEQN")
  
  names(df_strata)[names(df_strata) == response_var] <- "outcome"
  df_strata$outcome <- as.factor(df_strata$outcome)
  
  df_strata <- df_strata %>%
    mutate(
      day_group = case_when(
        n_days >= 1 & n_days <= 5 ~ "small",
        n_days >= 6 & n_days <= 7 ~ "large",
        TRUE ~ NA_character_
      )
    ) %>%
    filter(!is.na(day_group)) %>%
    mutate(
      day_group = factor(day_group),
      stratum   = interaction(outcome, day_group, drop = TRUE)
    )
  
  # -----------------------------
  # 2) Stratified split
  # -----------------------------
  train_ids <- c()
  for (s in levels(df_strata$stratum)) {
    idx <- which(df_strata$stratum == s)
    if (length(idx) == 0) next
    n_train_s <- floor(length(idx) * train_frac)
    if (n_train_s == 0) next
    train_ids <- c(train_ids, sample(df_strata$SEQN[idx], n_train_s))
  }
  
  train_pct <- unique(train_ids)
  test_pct  <- setdiff(df_strata$SEQN, train_pct)
  
  small_ids <- df_strata$SEQN[df_strata$day_group == "small"]
  large_ids <- df_strata$SEQN[df_strata$day_group == "large"]
  
  train_pct_small <- intersect(train_pct, small_ids)
  train_pct_large <- intersect(train_pct, large_ids)
  test_pct_small  <- intersect(test_pct,  small_ids)
  test_pct_large  <- intersect(test_pct,  large_ids)
  
  # -----------------------------
  # 3) Compute x_tilde
  # -----------------------------
  res_xtilde <- compute_xtilde_fullCvV(
    daily_df    = daily_df,
    person_info = person_info,
    train_ids   = train_pct,
    x_vars      = x_vars,
    Z_names     = Z_names
  )
  
  df_tilde <- res_xtilde$df_all
  x_tilde_cols <- paste0("x_tilde_", x_vars)
  
  keep_cols <- c("SEQN", "n_g", response_var, x_tilde_cols, Z_names)
  
  df_train <- df_tilde %>%
    filter(SEQN %in% train_pct) %>%
    dplyr::select(all_of(keep_cols))
  
  df_test <- df_tilde %>%
    filter(SEQN %in% test_pct) %>%
    dplyr::select(all_of(keep_cols))
  
  df_train_small <- df_train %>% filter(SEQN %in% train_pct_small)
  df_train_large <- df_train %>% filter(SEQN %in% train_pct_large)
  df_test_small  <- df_test  %>% filter(SEQN %in% test_pct_small)
  df_test_large  <- df_test  %>% filter(SEQN %in% test_pct_large)
  
  # -----------------------------
  # 4) |x_tilde - x_bar| summary
  # -----------------------------
  xbar_all <- daily_df %>%
    group_by(SEQN) %>%
    summarise(
      n_g = n(),
      across(all_of(x_vars), ~ mean(.x, na.rm = TRUE)),
      .groups = "drop"
    )
  
  df_compare <- df_tilde %>%
    dplyr::select(SEQN, n_g, all_of(x_tilde_cols)) %>%
    inner_join(xbar_all, by = c("SEQN", "n_g"))
  
  dmat <- as.matrix(df_compare[, x_tilde_cols, drop = FALSE]) -
    as.matrix(df_compare[, x_vars, drop = FALSE])
  
  dnorm <- sqrt(rowSums(dmat^2))
  
  is_small <- df_compare$n_g < 6
  is_large <- df_compare$n_g >= 6
  
  summ_rep <- c(
    mean_norm        = mean(dnorm, na.rm = TRUE),
    median_norm      = median(dnorm, na.rm = TRUE),
    q90_norm         = as.numeric(quantile(dnorm, 0.90, na.rm = TRUE)),
    mean_norm_small  = if (any(is_small)) mean(dnorm[is_small], na.rm = TRUE) else NA_real_,
    mean_norm_large  = if (any(is_large)) mean(dnorm[is_large], na.rm = TRUE) else NA_real_,
    mean_abs_1       = if (ncol(dmat) >= 1) mean(abs(dmat[, 1]), na.rm = TRUE) else NA_real_,
    mean_abs_2       = if (ncol(dmat) >= 2) mean(abs(dmat[, 2]), na.rm = TRUE) else NA_real_,
    mean_abs_3       = if (ncol(dmat) >= 3) mean(abs(dmat[, 3]), na.rm = TRUE) else NA_real_,
    n_total          = length(dnorm),
    n_small          = sum(is_small, na.rm = TRUE),
    n_large          = sum(is_large, na.rm = TRUE)
  )
  
  # -----------------------------
  # 5) Logistic regression
  # -----------------------------
  fmla <- as.formula(
    paste(response_var, "~", paste(c(x_tilde_cols, Z_names), collapse = " + "))
  )
  
  mdl <- glm(fmla, data = df_train, family = binomial)
  
  p_tr <- predict(mdl, df_train, type = "response")
  p_te <- predict(mdl, df_test,  type = "response")
  
  p_tr_small <- if (nrow(df_train_small) > 0) predict(mdl, df_train_small, type = "response") else numeric(0)
  p_tr_large <- if (nrow(df_train_large) > 0) predict(mdl, df_train_large, type = "response") else numeric(0)
  p_te_small <- if (nrow(df_test_small)  > 0) predict(mdl, df_test_small,  type = "response") else numeric(0)
  p_te_large <- if (nrow(df_test_large)  > 0) predict(mdl, df_test_large,  type = "response") else numeric(0)
  
  y_tr <- df_train[[response_var]]
  ths  <- seq(0, 1, by = 0.01)
  f1s  <- sapply(ths, function(t) metrics(y_tr, p_tr > t)["f1"])
  opt_t <- ths[which.max(f1s)]
  
  y_te <- df_test[[response_var]]
  
  auc_safe <- function(y, p) {
    if (length(unique(y)) < 2) return(NA_real_)
    as.numeric(pROC::auc(pROC::roc(y, p, quiet = TRUE)))
  }
  
  out_metrics <- c(
    auc_tr       = auc_safe(df_train[[response_var]], p_tr),
    auc_tr_small = if (length(p_tr_small) > 0) auc_safe(df_train_small[[response_var]], p_tr_small) else NA_real_,
    auc_tr_large = if (length(p_tr_large) > 0) auc_safe(df_train_large[[response_var]], p_tr_large) else NA_real_,
    n_tr_small   = sum(df_train$n_g < 6, na.rm = TRUE),
    
    auc          = auc_safe(df_test[[response_var]], p_te),
    auc_te_small = if (length(p_te_small) > 0) auc_safe(df_test_small[[response_var]], p_te_small) else NA_real_,
    auc_te_large = if (length(p_te_large) > 0) auc_safe(df_test_large[[response_var]], p_te_large) else NA_real_,
    n_te_small   = sum(df_test$n_g < 6, na.rm = TRUE),
    
    metrics(y_te, p_te > opt_t)
  )
  
  out <- c(out_metrics, summ_rep)
  out["seed"] <- seed
  out
}

## Results ------------------------------------------------------------------------------------------------
# SETTING 1
daily_df = cohort1_MIMS
person_info = cohort1_other_features
response_var = "DiffWalk"

library(doParallel)
n_cores <- parallel::detectCores() - 1
cl <- makeCluster(n_cores)
registerDoParallel(cl)
repeated_CvV1 <- foreach(repeated = 1:100,
                         .packages = c("dplyr","lme4","pROC"),
                         .combine=rbind,
                         .errorhandling = "remove") %dopar%{
                           tmp <- eval_CvV(daily_df = daily_df,
                                           person_info = person_info,
                                           response_var = response_var,
                                           train_frac = 0.8, seed = repeated)
                           tmp
                         }
stopCluster(cl)
rep_summ1 <- as.data.frame(repeated_CvV1)
res_CvV1 <- cbind(colMeans(repeated_CvV1), apply(repeated_CvV1, 2, sd))

# SETTING 2
daily_df = cohort2_MIMS
person_info = cohort2_other_features
response_var = "LowPhysFunc"

library(doParallel)
n_cores <- parallel::detectCores() - 1
cl <- makeCluster(n_cores)
registerDoParallel(cl)
repeated_CvV2 <- foreach(repeated = 1:100,
                         .packages = c("dplyr","lme4","pROC"),
                         .combine=rbind,
                         .errorhandling = "remove") %dopar%{
                           tmp <- eval_CvV(daily_df = daily_df,
                                           person_info = person_info,
                                           response_var = response_var,
                                           train_frac = 0.8, seed = repeated)
                           tmp
                         }
stopCluster(cl)
rep_summ2 <- as.data.frame(rep_summ2)
res_CvV2 <- cbind(colMeans(repeated_CvV2), apply(repeated_CvV2, 2, sd))