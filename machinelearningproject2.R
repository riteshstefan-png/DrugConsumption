library(dplyr)
library(caret)

# 1. Load and prepare data
dataset <- read.csv("drug_consumption.data", header = FALSE)
names(dataset) <- c("id","age","gender","education","country","ethnicity","nscore","escore","oscore","ascore","cscore","impulsive","ss","alcohol","amphet","amyl","benzo","caf","cannabis","choc","coke","crack","ecstasy","heroin","ketamine","legalh","LSD","meth","mushrooms","nicotine","semeron","vsa")

dataset$mushroomfactor <- factor(dataset$mushrooms, levels = paste0("CL", 0:6))
dataset$mushroombin <- factor(ifelse(dataset$mushroomfactor == "CL0", 0, 1)) # Must be a factor for caret classification

# 2. Set up 10-fold cross-validation
set.seed(123) # For reproducible results
train_control <- trainControl(method = "cv", number = 10)

# 3. Train the logistic regression model using k-fold CV
cv_model <- train(
  mushroombin ~ age + gender + education + country + ethnicity + nscore + escore + oscore + ascore + cscore + impulsive + ss,
  data = dataset,
  method = "glm",
  family = binomial,
  trControl = train_control
)

# 4. View results
summary(cv_model)
# View confusion matrix across all folds
confusionMatrix(cv_model)
