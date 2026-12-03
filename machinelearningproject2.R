library(dplyr)
library(boot)
library(randomForest)
library(e1071)
library(glmnet)
library(MASS)
library(ROCR)
library(h2o)

# 1. Load and prepare data
dataset <- read.csv("drug_consumption.data", header = FALSE)
names(dataset) <- c("id","age","gender","education","country","ethnicity",
                    "nscore","escore","oscore","ascore","cscore","impulsive","ss",
                    "alcohol","amphet","amyl","benzo","caf","cannabis","choc",
                    "coke","crack","ecstasy","heroin","ketamine","legalh","LSD",
                    "meth","mushrooms","nicotine","semeron","vsa")

dataset$mushroomfactor <- factor(dataset$mushrooms, levels = paste0("CL", 0:6))
dataset$mushroombin <- factor(ifelse(dataset$mushroomfactor == "CL0", "No", "Yes"), 
                              levels = c("No", "Yes"))
dataset$mushroom_num <- ifelse(dataset$mushroombin == "Yes", 1, 0)

predictors <- c("age", "gender", "education", "country", "ethnicity", 
                "nscore", "escore", "oscore", "ascore", "cscore", 
                "impulsive", "ss")
formula_obj <- as.formula(paste("mushroombin ~", paste(predictors, collapse = " + ")))
formula_num <- as.formula(paste("mushroom_num ~", paste(predictors, collapse = " + ")))

# 2. Create ONE master set of stratified 10-fold indices (base R only)
set.seed(123)
dataset$fold_id <- NA
for (lvl in levels(dataset$mushroombin)) {
  idx <- which(dataset$mushroombin == lvl)
  dataset$fold_id[idx] <- sample(rep(1:10, length.out = length(idx)))
}

# 3. CV Error via boot::cv.glm() for Logistic Regression
m_glm_full <- glm(formula_num, data = dataset, family = binomial)
cost_acc <- function(r, pi = 0) mean(abs(r - pi) > 0.5) # Misclassification error

set.seed(123)
cv_boot_glm <- cv.glm(dataset, m_glm_full, cost = cost_acc, K = 10)
cat("boot::cv.glm 10-Fold Accuracy (Logistic Regression):", round(1 - cv_boot_glm$delta[1], 4), "\n")

# 4. Out-of-Fold (OOF) Predictions on exact same folds for ROCR & Accuracy
oof_glm   <- numeric(nrow(dataset))
oof_step  <- numeric(nrow(dataset))
oof_rf    <- numeric(nrow(dataset))
oof_svm   <- numeric(nrow(dataset))

set.seed(123)
for (k in 1:10) {
  train_data <- dataset[dataset$fold_id != k, ]
  test_data  <- dataset[dataset$fold_id == k, ]
  
  # Logistic Regression
  fit_glm <- glm(formula_obj, data = train_data, family = binomial)
  oof_glm[dataset$fold_id == k] <- predict(fit_glm, newdata = test_data, type = "response")
  
  # Stepwise AIC Logistic Regression
  fit_step <- stepAIC(fit_glm, direction = "both", trace = FALSE)
  oof_step[dataset$fold_id == k] <- predict(fit_step, newdata = test_data, type = "response")
  
  # Random Forest (randomForest)
  fit_rf <- randomForest(formula_obj, data = train_data, ntree = 500)
  oof_rf[dataset$fold_id == k] <- predict(fit_rf, newdata = test_data, type = "prob")[, "Yes"]
  
  # RBF SVM (e1071) - probability = TRUE enables Platt scaling
  fit_svm <- svm(formula_obj, data = train_data, kernel = "radial", scale = TRUE, probability = TRUE)
  svm_preds <- predict(fit_svm, newdata = test_data, probability = TRUE)
  oof_svm[dataset$fold_id == k] <- attr(svm_preds, "probabilities")[, "Yes"]
}

# 5. Lasso (alpha = 1) using cv.glmnet on the exact same fold_id
X <- model.matrix(formula_obj, data = dataset)[, -1]
y <- dataset$mushroom_num

set.seed(123)
cv_lasso <- cv.glmnet(X, y, family = "binomial", alpha = 1, 
                      foldid = dataset$fold_id, keep = TRUE)

# Extract OOF predictions at lambda.min
best_idx <- which(cv_lasso$lambda == cv_lasso$lambda.min)
oof_lasso <- plogis(cv_lasso$fit.preval[, best_idx])

# View which features Lasso kept vs. shrunk to zero
print(coef(cv_lasso, s = "lambda.min"))

# 6. H2O Neural Network on the exact same fold_id
h2o.init(nthreads = -1)
h2o.no_progress()

data_h2o <- as.h2o(dataset[, c(predictors, "mushroombin", "fold_id")])

m_nn <- h2o.deeplearning(
  x = predictors,
  y = "mushroombin",
  training_frame = data_h2o,
  fold_column = "fold_id",
  seed = 123,
  reproducible = TRUE,
  activation = "RectifierWithDropout",
  hidden = c(32, 16),
  input_dropout_ratio = 0.1,
  hidden_dropout_ratios = c(0.3, 0.3),
  l2 = 1e-4,
  epochs = 100,
  stopping_rounds = 5,
  stopping_metric = "AUC",
  keep_cross_validation_predictions = TRUE
)

oof_nn <- as.data.frame(h2o.cross_validation_holdout_predictions(m_nn))$Yes
h2o.shutdown(prompt = FALSE)

# 7. Evaluate ROC AUC (via ROCR) and Accuracy
actual_num <- dataset$mushroom_num

evaluate_preds <- function(probs, name) {
  # ROCR prediction and AUC calculation
  pred_obj <- prediction(probs, actual_num)
  auc_val  <- performance(pred_obj, measure = "auc")@y.values[[1]]
  
  # Classification Accuracy at 0.50 cutoff
  pred_class <- ifelse(probs >= 0.5, 1, 0)
  acc_val    <- mean(pred_class == actual_num)
  
  data.frame(
    Model    = name,
    ROC_AUC  = round(auc_val, 4),
    Accuracy = round(acc_val, 4),
    row.names = NULL
  )
}

leaderboard <- bind_rows(
  evaluate_preds(oof_glm,   "Logistic Regression"),
  evaluate_preds(oof_lasso, "Lasso (glmnet)"),
  evaluate_preds(oof_step,  "Stepwise AIC GLM"),
  evaluate_preds(oof_rf,    "Random Forest"),
  evaluate_preds(oof_svm,   "RBF SVM (e1071)"),
  evaluate_preds(oof_nn,    "H2O Neural Network")
) %>% arrange(desc(ROC_AUC))

print(leaderboard)
