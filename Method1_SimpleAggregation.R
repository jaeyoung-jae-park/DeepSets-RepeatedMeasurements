# Clear workspace
rm(list = ls())

# Load library
library(dplyr)
library(lme4)
library(MASS)
library(pROC)
library(doParallel)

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

cohort1_MIMS_summary <- cohort1_MIMS %>% group_by(SEQN) %>% 
  summarise(PAXMTSD_mean = mean(PAXMTSD),
            PAXWWMD_mean = mean(PAXWWMD),
            PAXSWMD_mean = mean(PAXSWMD),
            PAXMTSD_n = n())

cohort1_df <- merge(cohort1_MIMS_summary,
                    cohort1_other_features[, c("SEQN", 'PAQ610', 'PAQ625', 'PAQ640', 'PAQ655','PAQ670',
                                               "RIAGENDR", 'RIDAGEYR', 'RIDRETH1', 'DMDEDUC2', 'DMDMARTL','INDHHIN2',
                                               'MCQ365A', 'MCQ365B', 'MCQ370A', 'MCQ370B',
                                               "DiffWalk")])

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

cohort2_MIMS_summary <- cohort2_MIMS %>% group_by(SEQN) %>% 
  summarise(PAXMTSD_mean = mean(PAXMTSD),
            PAXWWMD_mean = mean(PAXWWMD),
            PAXSWMD_mean = mean(PAXSWMD),
            PAXMTSD_n = n())

cohort2_df <- merge(cohort2_MIMS_summary,
                    cohort2_other_features[, c("SEQN", 'PAQ610', 'PAQ625', 'PAQ640', 'PAQ655','PAQ670',
                                               "RIAGENDR", 'RIDAGEYR', 'RIDRETH1', 'DMDEDUC2', 'DMDMARTL','INDHHIN2',
                                               'MCQ365A', 'MCQ365B', 'MCQ370A', 'MCQ370B',
                                               "LowPhysFunc")])

## Method 1 -----------------------------------------------------------------------------------------------
metrics <- function(test_label, test_vector){
  cont <- table(test_label, test_vector)
  recall <- ifelse(ncol(cont)>1, cont[2,2]/sum(cont[2,]), 0)
  prec <- ifelse(ncol(cont)>1, cont[2,2]/sum(cont[,2]), 0)
  return(c(
    acc = sum(diag(cont))/length(test_label),
    recall = recall,
    prec = prec,
    f1 = 2/(1/recall + 1/prec)
  ))
}

eval_glmnet <- function(design_mat, response_var, PAX_n, train_frac = 0.8, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  
  # y should be 0/1 (or coercible)
  y_all <- response_var
  if (is.factor(y_all)) y_all <- as.integer(y_all) - 1
  y_all <- as.numeric(y_all)
  
  # day-count group: small (1-5) vs large (>=6)
  day_grp <- ifelse(PAX_n < 6, "small", "large")
  
  # joint stratum = outcome x day-group
  stratum <- interaction(y_all, day_grp, drop = TRUE)
  
  # ---- stratified TRAIN split (within each stratum) ----
  train_idx <- integer(0)
  for (s in levels(stratum)) {
    idx_s <- which(stratum == s)
    n_s <- length(idx_s)
    if (n_s == 0) next
    
    n_train_s <- floor(n_s * train_frac)
    # if too small, skip allocating to train (keeps test non-empty sometimes)
    if (n_train_s < 1) next
    
    train_idx <- c(train_idx, sample(idx_s, n_train_s))
  }
  train_idx <- sort(unique(train_idx))
  
  # test is complement
  test_idx <- setdiff(seq_len(nrow(design_mat)), train_idx)
  
  # fallback: if stratification produced an empty TRAIN set (rare), do random split
  if (length(train_idx) == 0) {
    train_idx <- sample(seq_len(nrow(design_mat)), floor(nrow(design_mat) * train_frac))
    test_idx  <- setdiff(seq_len(nrow(design_mat)), train_idx)
  }
  
  x_train <- design_mat[train_idx, , drop = FALSE]; y_train <- y_all[train_idx]
  x_test  <- design_mat[test_idx,  , drop = FALSE]; y_test  <- y_all[test_idx]
  n_train <- PAX_n[train_idx]; n_test <- PAX_n[test_idx]
  
  glmnet.mdl <- cv.glmnet(x = x_train, y = y_train, family = "binomial")
  p_train <- as.numeric(predict(glmnet.mdl, newx = x_train, s = "lambda.min", type = "response"))
  p_test  <- as.numeric(predict(glmnet.mdl, newx = x_test,  s = "lambda.min", type = "response"))
  
  # optimal threshold (F1 on train)
  perf <- do.call("rbind", lapply(seq(0, 1, 0.001), function(thres) {
    c(thres = thres, metrics(y_train, p_train > thres))
  }))
  opt_thres <- perf[which.max(perf[, "f1"]), "thres"]
  
  # AUC helpers: return NA if subset doesn't have both classes
  safe_auc <- function(y, p) {
    y <- as.numeric(y)
    if (length(unique(y)) < 2) return(NA_real_)
    as.numeric(pROC::auc(pROC::roc(y, p, quiet = TRUE)))
  }
  
  # train/test subgroup indices
  tr_small <- which(n_train < 6)
  tr_large <- which(n_train >= 6)
  te_small <- which(n_test < 6)
  te_large <- which(n_test >= 6)
  
  c(
    auc_tr       = safe_auc(y_train, p_train),
    auc_tr_small = safe_auc(y_train[tr_small], p_train[tr_small]),
    auc_tr_large = safe_auc(y_train[tr_large], p_train[tr_large]),
    n_tr_small   = sum(n_train < 6),
    
    auc          = safe_auc(y_test, p_test),
    auc_te_small = safe_auc(y_test[te_small], p_test[te_small]),
    auc_te_large = safe_auc(y_test[te_large], p_test[te_large]),
    n_te_small   = sum(n_test < 6),
    
    metrics(y_test, p_test > opt_thres)
  )
}

## Results ------------------------------------------------------------------------------------------------
# SETTING 1
cohort_df = cohort1_df
person_info = cohort1_other_features
response <- cohort_df$DiffWalk
cohort_mat <- model.matrix(~ . - DiffWalk - SEQN - PAXMTSD_n, cohort_df)[, - 1]

library(doParallel)
n_cores <- detectCores(all.tests = FALSE, logical = TRUE) - 1
cl <- makeCluster(n_cores)
registerDoParallel(cl)
repeated_glmnet <- foreach(repeated = 1:100, .packages = c("glmnet", "pROC"),
                           .combine=rbind, .errorhandling = "remove") %dopar%{
  set.seed(repeated)
  tmp <- eval_glmnet(cohort_mat, response, cohort_df$PAXMTSD_n)
  tmp
}
stopCluster(cl)
res_glmnet <- data.frame(mean = apply(repeated_glmnet, 2, function(x) mean(x, na.rm = T)), row.names =names(colMeans(repeated_glmnet)))
cbind(res_glmnet, sd = apply(repeated_glmnet, 2, function(x) sd(x, na.rm = T)))

# SETTING 2
cohort_df = cohort2_df
person_info = cohort2_other_features
response <- cohort_df$LowPhysFunc
cohort_mat <- model.matrix(~ . - LowPhysFunc - SEQN - PAXMTSD_n, cohort_df)[,- 1]

library(doParallel)
n_cores <- detectCores(all.tests = FALSE, logical = TRUE) - 1
cl <- makeCluster(n_cores)
registerDoParallel(cl)
repeated_glmnet <- foreach(repeated = 1:100, .packages = c("glmnet", "pROC"),
                           .combine=rbind, .errorhandling = "remove") %dopar%{
  set.seed(repeated)
  tmp <- eval_glmnet(cohort_mat, response, cohort_df$PAXMTSD_n)
  tmp
}
stopCluster(cl)
res_glmnet <- data.frame(mean = apply(repeated_glmnet, 2, function(x) mean(x, na.rm = T)), row.names =names(colMeans(repeated_glmnet)))
cbind(res_glmnet, sd = apply(repeated_glmnet, 2, function(x) sd(x, na.rm = T)))