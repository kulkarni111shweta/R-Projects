# ISLR Credit Card Defaults

install.packages("ISLR")
install.packages("MLeval")
install.packages("corpora")

# Load necessary libraries
library(ISLR) # default dataset
library(reshape2) # melting
library(ggplot2) # graphs
library(caret) # CV
library(MLeval) # ROC curves
library(MASS) # LDA 
library(tictoc) # time comparison
library(class) # knn
library(corpora) # imbalanced data
library(ROSE) # for SMOTE

# Exploratory data analysis for initial check 
head(Default)  # Show the first few lines
str(Default)
summary(Default) # Summary of values (student and default converted to 1, 2)

credit_data <- Default # Convert for readability

cat("Summary Statistics:\n") # To ensure new line appears in structured format
cat("\nDefault Rate: ", sum(credit_data$default == "Yes") / nrow(credit_data) * 100, "%\n", sep="") 

## Initial Box-plots
par(mfrow=c(1,2))
boxplot(balance ~ default, data=credit_data, main="Balance by Default Status", xlab="Default Status", ylab="Balance") 
boxplot(income ~ default, data=credit_data, main="Income by Default Status", xlab="Default Status", ylab="Income") 
par(mfrow=c(1,1))

## Student and Default status relationship
table_student_default <- table(credit_data$student, credit_data$default)
barplot(table_student_default, main="Default by Student Status", xlab="Default", ylab="Count", col=c("skyblue", "salmon"), legend.text=c("No", "Yes"), args.legend=list(title="Student"))

## Rescale
scalpm1 <- function(x){(x - (min(x) + max(x)) / 2) / (0.5 * (max(x) - min(x)))}

## Convert to data frame
scaled_credit <- data.frame(
  default = as.factor(credit_data$default),
  student = ifelse(credit_data$student == 'Yes', 1, 0), 
  balance = scalpm1(credit_data$balance),
  income = scalpm1(credit_data$income)
)

## Convert default to factor and relevel
scaled_credit$default <- relevel(scaled_credit$default, ref = 'Yes')

## Create melted dataset for easier visualization
scaled_credit.melt <- melt(scaled_credit, id = c("default", "student"))

## Default vs variables
ggplot(data = scaled_credit.melt, aes(x = variable, y = value)) +
  geom_boxplot(aes(fill = default)) +
  labs(title = "Scaled Variables by Default Status")

## Student vs variables
ggplot(data = scaled_credit.melt, aes(x = variable, y = value)) +
  geom_boxplot(aes(fill = factor(student))) +
  labs(title = "Scaled Variables by Student Status", fill = "Student")

## Classification
scaled_credit$student <- ifelse(credit_data$student == 'Yes', 1, 0)  
scaled_credit$default <- as.factor(scaled_credit$default)  
scaled_credit$default <- relevel(scaled_credit$default, ref = 'Yes')  

## Confusion matrix function
compute_conf_matrix <- function(model, data, positive_class) {
  pred <- predict(model, data)
  conf_mat <- confusionMatrix(pred, data$default, positive = positive_class)
  conf_mat_percent <- conf_mat$table / sum(conf_mat$table) * 100
  
  cat('Confusion Matrix (%)\n')
  print(round(conf_mat_percent, 2))
  
  conf_mat_count <- conf_mat$table
  cat('Confusion Matrix (counts)\n')
  print(conf_mat_count)
  
  acc <- conf_mat$overall["Accuracy"]
  sens <- conf_mat$byClass["Sensitivity"]
  spec <- conf_mat$byClass["Specificity"]
  bal_acc <- (sens + spec) / 2  
  inform <- sens + spec - 1     
  prev <- sum(data$default == positive_class) / nrow(data)  
  
  perf_measures <- data.frame(
    Accuracy = acc, 
    Sensitivity = sens, 
    Specificity = spec, 
    Balanced_Accuracy = bal_acc, 
    Informedness = inform, 
    Prevalence = prev
  )
  cat("Performance Measures from Confusion Matrix\n")
  print(perf_measures)
  
  sens_ci <- conf_mat$byClass["Sensitivity"] + c(-1, 1) * 1.96 * sqrt(sens * (1 - sens) / sum(data$default == positive_class))
  spec_ci <- conf_mat$byClass["Specificity"] + c(-1, 1) * 1.96 * sqrt(spec * (1 - spec) / sum(data$default != positive_class))
  
  ci_measures <- data.frame(
    SensitivityLo = sens_ci[1], 
    SensitivityHi = sens_ci[2], 
    SpecificityLo = spec_ci[1], 
    SpecificityHi = spec_ci[2]
  )
  cat("Approximate 95% CI for Sensitivity, Specificity\n")
  print(ci_measures)
  
  return(list(
    accuracy = acc,
    sensitivity = sens,
    specificity = spec,
    balanced_accuracy = bal_acc,
    informedness = inform
  ))
}

# Set up cross-validation method
set.seed(1945911)  
trainControl <- trainControl(
  method = 'repeatedcv',  
  number = 10,            
  repeats = 5,            
  classProbs = TRUE,      
  savePredictions = TRUE  
)

# Create mid-range values for prediction
midrange_student <- data.frame(
  default = factor("No", levels = c("No", "Yes")),
  student = 1,
  balance = 0,  
  income = 0    
)

midrange_nonstudent <- data.frame(
  default = factor("No", levels = c("No", "Yes")),
  student = 0,
  balance = 0,  
  income = 0    
)

## LDA Model
set.seed(1945911) 
trainMeth <- trainControl(method = 'repeatedcv', number = 10, repeats = 5, 
                          classProbs = TRUE, savePredictions = TRUE) 
tic() 

ldaModel <- train(default ~ ., data = scaled_credit,  
                  method = "lda",
                  trControl = trainMeth)

lda_time <- toc()  
lda_time <- lda_time$toc - lda_time$tic

print(ldaModel$finalModel) 

compute_conf_matrix(ldaModel, scaled_credit, 'Yes')  

ROCobj <- evalm(ldaModel, title = 'Plot for LDA')  

# Prediction for default credit card 
predvals <- data.frame(default = 1, student = 0, income = 0, balance = 0)  
predict(ldaModel, predvals) 

ldaPreds <- predict(ldaModel, scaled_credit)

# Confusion matrix of predictions
confusionMatrix(data = ldaPreds, reference = scaled_credit$default, mode = 'prec_recall')

###############################################################################

## KNN ########################################################################

k = trunc(sqrt(length(scaled_credit$default))) # find k based on dataset
set.seed(1945911) # consistent random variables
trainMeth = trainControl(method = 'repeatedcv', number = 10, repeats = 5, # CV
                         classProbs = T, savePredictions = T) 

tic() # start time

knnModel <- train(default ~ ., data = scaled_credit, # train the data
                  method = 'knn',
                  tuneGrid = data.frame(k = k),
                  trControl = trainMeth)
knn_time <- toc()
knn_time <- knn_time$toc - knn_time$tic

print(knnModel$finalModel) # summary

compute_conf_matrix(knnModel, scaled_credit, 'Yes') # confusion matrix

ROCobj = evalm(knnModel, title = 'Plot for knn') # ROC

# prediction for default credit card 
predvals = data.frame(default = 1, student = 0, income = 0, balance = 0) # setup
predict(knnModel, predvals) # predict
knnPreds = predict(knnModel, scaled_credit)

# confusion matrix of predictions
confusionMatrix(data = knnPreds, reference = scaled_credit$default, mode = 'prec_recall')
###############################################################################

## NNet #######################################################################

set.seed(1945911) # consistent random variables
trainMeth = trainControl(method = 'repeatedcv', number = 10, repeats = 5, # CV
                         classProbs = T, savePredictions = T) 

tic() # start time

nnetModel <- train(default ~ ., data = scaled_credit,
                   method = 'nnet',
                   trace = F,
                   trControl = trainMeth)
nnet_time <- toc()
nnet_time <- nnet_time$toc - nnet_time$tic

# summary
print(nnetModel$finalModel$n)
print(nnetModel$finalModel$wts)


compute_conf_matrix(nnetModel, scaled_credit, 'Yes') # confusion matrix

ROCobj = evalm(nnetModel, title = 'Plot for nnet') # ROC

# prediction for default credit card 
predvals = data.frame(default = 1, student = 0, income = 0, balance = 0) # setup
predict(nnetModel, predvals) # predict
nnetPreds = predict(nnetModel, scaled_credit)

# confusion matrix of predictions
confusionMatrix(data = nnetPreds, reference = scaled_credit$default, mode = 'prec_recall')
###############################################################################

## glm ########################################################################

set.seed(1945911) # consistent random variables
trainMeth = trainControl(method = 'repeatedcv', number = 10, repeats = 5, # CV
                         classProbs = T, savePredictions = T) 

tic() # start time

logRegModel <- train(default ~ ., data = scaled_credit, # train the data
                     method = 'glm',
                     family = 'binomial',
                     trControl = trainMeth)
logreg_time <- toc()
logreg_time <- logreg_time$toc - logreg_time$tic

# summary
print(logRegModel$finalModel)

compute_conf_matrix(logRegModel, scaled_credit, 'Yes') # confusion matrix

ROCobj = evalm(logRegModel, title = 'Plot for logReg') # ROC

# prediction for default credit card 
predvals = data.frame(default = 1, student = 0, income = 0, balance = 0) # setup
predict(logRegModel, predvals) # predict
logregPreds = predict(logRegModel, scaled_credit)

# confusion matrix of predictions
confusionMatrix(data = logregPreds, reference = scaled_credit$default, mode = 'prec_recall')
###############################################################################

## Compare Computation Time
computation_times <- data.frame(
  Model = c('LDA', 'k-NN', 'Neural Network', 'Logistic Regression'),
  Time_seconds = c(lda_time, knn_time, nnet_time, logreg_time)
)
cat('\nComputation Times (seconds):\n')
print(computation_times)

## Roc curve comparison
cat('\n\n--- ROC Curves and AUC Values ---\n')

# Generate ROC curves for all models
roc_results <- evalm(
  list(LDA = ldaModel, KNN = knnModel, 
       NNET = nnetModel, LogReg = logRegModel),
  gnames = c('LDA', 'k-NN', 'Neural Network', 'Logistic Regression'),
  title = 'ROC Curves Comparison'
)

## IMBALANCED DATA ############################################################

## create imbalanced data
# all 'no' and 'yes' rows
scaled_credit_no = scaled_credit[scaled_credit$default == 'No', ]
scaled_credit_yes = scaled_credit[scaled_credit$default == 'Yes', ]

# balance the data
sample_size <- min(trunc(0.1 * nrow(scaled_credit_no)), nrow(scaled_credit_yes))
scaled_credit_yes_part <- scaled_credit_yes[sample(nrow(scaled_credit_yes), sample_size, replace = FALSE), ]
scaled_credit_imbal = rbind(scaled_credit_yes_part, scaled_credit_no)


## lda ########################################################################
set.seed(1945911) # consistent random variables
trainMeth = trainControl(method = 'repeatedcv', number = 10, repeats = 5, # CV
                         classProbs = T, savePredictions = T) 

tic() # start time

ldaModel <- train(default ~ ., data = scaled_credit_imbal, # train balanced data
                  method = 'lda',
                  trControl = trainMeth)
toc() # end time

# summary
print(ldaModel$finalModel)

compute_conf_matrix(ldaModel, scaled_credit_imbal, 'Yes') # confusion matrix

ROCobj = evalm(ldaModel, title = 'Plot for LDA') # ROC
###############################################################################

## SMOTE LDA ##################################################################

# Load required libraries
library(caret)
library(themis)

# Step 1: Check for missing values and remove them
scaled_credit_clean <- na.omit(scaled_credit)

# Step 2: Convert 'default' to factor
scaled_credit_clean$default <- as.factor(scaled_credit_clean$default)
scaled_credit_clean$default <- relevel(scaled_credit_clean$default, ref = 'Yes')

# Step 3: Define train control with SMOTE
train_ctrl <- trainControl(method = 'repeatedcv', number = 10, repeats = 5, 
                           classProbs = TRUE, savePredictions = TRUE, 
                           sampling = "smote")  # SMOTE applied within training

# Step 4: Train LDA model with SMOTE applied during cross-validation
set.seed(1945911)
ldaModel <- train(default ~ ., data = scaled_credit_clean,  
                  method = "lda",
                  trControl = train_ctrl)

# Step 5: Print model summary
print(ldaModel)


compute_conf_matrix(ldaModel, scaled_credit_imbal, 'Yes') # confusion matrix

ROCobj = evalm(ldaModel, title = 'Plot for SMOTE LDA') # ROC

