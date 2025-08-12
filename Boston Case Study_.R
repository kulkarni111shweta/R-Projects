# Boston Housing Case Study - Part 1

# Load necessary libraries
library(readxl)
install.packages("car") # Installation of Car for detail analysis
library(car)
library(ggplot2)  # For visualization

# Read data
boston840 <- read_excel("boston840.xlsx")
View(boston840)

# Function to scale variables to [-1,1]
scalpm1 <- function(x) {(x - (min(x) + max(x)) / 2) / (.5 * (max(x) - min(x)))}

# Create transformed dataset
boston840s <- data.frame(
  CMEDV = boston840$CMEDV,
  sCRIM = scalpm1(boston840$CRIM),
  sINDUS = scalpm1(boston840$INDUS),
  sNOX = scalpm1(boston840$NOX),
  sRM = scalpm1(boston840$RM),
  sAGE = scalpm1(boston840$AGE),
  sDIS = scalpm1(boston840$DIS),
  sTAX = scalpm1(boston840$TAX),
  sPTRATIO = scalpm1(boston840$PTRATIO),
  sLSTAT = scalpm1(boston840$LSTAT)
)

# Identify nonlinear relationships (pairs plot)
pairs(boston840s, cex = 0.5)

# Model summary
summary(nonlinear_model)

# Log-transform variables with strong nonlinearity
boston840s$sLOG_CRIM <- scalpm1(log(boston840$CRIM + 1)) # log-transform crime rate 
boston840s$sLOG_DIS <- scalpm1(log(boston840$DIS + 1))  # log-transform distance to employment centers 

# Add quadratic terms
boston840s$sRM2 <- boston840s$sRM^2 # Quadratic term for RM
boston840s$sLSTAT2 <- boston840s$sLSTAT^2  # Quadratic term for LSTAT

# Build nonlinear regression model
nonlinear_model = lm(CMEDV ~ sLOG_CRIM + sINDUS + sNOX + sRM + sRM2 + sAGE + sLOG_DIS + sTAX + sPTRATIO + sLSTAT + sLSTAT2, data = boston840s)

vif(nonlinear_model) # Variance Inflation Factor (VIF) to check multicollinearity

# Residual diagnostics
par(mfrow = c(2, 3))
acf(nonlinear_model$residuals)
plot(nonlinear_model, ask = FALSE, add.smooth = FALSE, ann = FALSE)
par(mfrow = c(1, 1))  # Reset plotting

# Residual plots to verify transform effectiveness and
par(mfrow = c(3, 3))
plot(boston840s$sLOG_CRIM, nonlinear_model$residuals, main="sLOG_CRIM Residuals")
plot(boston840s$sINDUS, nonlinear_model$residuals, main="sINDUS Residuals")
plot(boston840s$sNOX, nonlinear_model$residuals, main="sNOX Residuals")
plot(boston840s$sRM, nonlinear_model$residuals, main="sRM Residuals")
plot(boston840s$sRM2, nonlinear_model$residuals, main="sRM2 Residuals")
plot(boston840s$sAGE, nonlinear_model$residuals, main="sAGE Residuals")
plot(boston840s$sLOG_DIS, nonlinear_model$residuals, main="sLOG_DIS Residuals")
plot(boston840s$sTAX, nonlinear_model$residuals, main="sTAX Residuals")
plot(boston840s$sLSTAT2, nonlinear_model$residuals, main="sLSTAT2 Residuals")


# Identify and remove outliers in sLOG_DIS
boxplot(boston840s$sLOG_DIS, main = "Boxplot of sLOG_DIS", col = "lightblue")
outlier_threshold <- quantile(boston840s$sLOG_DIS, probs = c(0.01, 0.99))  
boston840s_clean <- boston840s[boston840s$sLOG_DIS > outlier_threshold[1] & boston840s$sLOG_DIS < outlier_threshold[2], ]

# Build refined nonlinear regression model
refined_nonlinear_model <- lm(CMEDV ~ sLOG_CRIM + sINDUS + sNOX + sRM + sRM2 + sAGE + sLOG_DIS + sTAX + sPTRATIO + sLSTAT + sLSTAT2, data = boston840s_clean)

# Model summary
summary(refined_nonlinear_model)

# Variance Inflation Factor (VIF) to check multicollinearity
vif(refined_nonlinear_model)

# Residual diagnostics
par(mfrow = c(2, 2))
plot(refined_nonlinear_model, ask = FALSE, add.smooth = FALSE, ann = FALSE)
par(mfrow = c(1, 1))

# Residual plots to verify transformation effectiveness
par(mfrow = c(3, 3))
plot(boston840s_clean$sLOG_CRIM, refined_nonlinear_model$residuals, main="sLOG_CRIM Residuals")
plot(boston840s_clean$sINDUS, refined_nonlinear_model$residuals, main="sINDUS Residuals")
plot(boston840s_clean$sNOX, refined_nonlinear_model$residuals, main="sNOX Residuals")
plot(boston840s_clean$sRM, refined_nonlinear_model$residuals, main="sRM Residuals")
plot(boston840s_clean$sRM2, refined_nonlinear_model$residuals, main="sRM2 Residuals")
plot(boston840s_clean$sAGE, refined_nonlinear_model$residuals, main="sAGE Residuals")
plot(boston840s_clean$sLOG_DIS, refined_nonlinear_model$residuals, main="sLOG_DIS Residuals")
plot(boston840s_clean$sTAX, refined_nonlinear_model$residuals, main="sTAX Residuals")
plot(boston840s_clean$sLSTAT2, refined_nonlinear_model$residuals, main="sLSTAT2 Residuals")
par(mfrow = c(1, 1))

# Compute forecast confidence and prediction intervals 
new_cases = data.frame( sLOG_CRIM = 0, sINDUS = 0, sNOX = 0, sRM = 0, sRM2 = 0, sAGE = 0, sLOG_DIS = 0, sTAX = 0, sPTRATIO = 0, sLSTAT = 0, sLSTAT2 = 0)  # Adjust values for desired predictions

# Predict housing prices with confidence intervals for the new input data
conf_interval = predict(refined_nonlinear_model, new_cases, interval = "confidence", level = 0.95)

# Check the predicted values along with their confidence intervals
print(conf_interval)

# Predict housing prices with prediction intervals for the new input data
prediction_interval = predict(refined_nonlinear_model, new_cases, interval = "prediction", level = 0.95)

# Check the predicted values along with their prediction intervals
print(prediction_interval)

# Boston Housing Case Study - Final part with Linear Regression, Gaussian Process, and Neural Network 

# Load necessary libraries
install.packages("car")
library(car)
install.packages("ggplot2")
library(ggplot2)
install.packages("readxl")
library(readxl)
install.packages("tictoc")
library(tictoc)
install.packages("nnet")
library(nnet)

boston840 <- read_excel("boston840.xlsx") # Read Data
View(boston840)

# Function to scale variables to [-1,1]
scalpm1 <- function(x) {(x - (min(x) + max(x)) / 2) / (.5 * (max(x) - min(x)))}

# Create transformed dataset
boston840s <- data.frame(
  CMEDV = boston840$CMEDV,
  sCRIM = scalpm1(boston840$CRIM),
  sINDUS = scalpm1(boston840$INDUS),
  sNOX = scalpm1(boston840$NOX),
  sRM = scalpm1(boston840$RM),
  sAGE = scalpm1(boston840$AGE),
  sDIS = scalpm1(boston840$DIS),
  sTAX = scalpm1(boston840$TAX),
  sPTRATIO = scalpm1(boston840$PTRATIO),
  sLSTAT = scalpm1(boston840$LSTAT)
)

# Log-transform variables with strong nonlinearity
boston840s$sLOG_CRIM <- scalpm1(log(boston840$CRIM + 1)) # log-transform crime rate 
boston840s$sLOG_DIS <- scalpm1(log(boston840$DIS + 1))  # log-transform distance to employment centers

# Add quadratic terms
boston840s$sRM2 <- boston840s$sRM^2 # Quadratic term for RM
boston840s$sLSTAT2 <- boston840s$sLSTAT^2  # Quadratic term for LSTAT

# Identify and remove outliers in sLOG_DIS
outlier_threshold <- quantile(boston840s$sLOG_DIS, probs = c(0.01, 0.99))  
boston840s_clean <- boston840s[boston840s$sLOG_DIS > outlier_threshold[1] & 
                                 boston840s$sLOG_DIS < outlier_threshold[2], ]

# Define model formula
model_formula <- CMEDV ~ sLOG_CRIM + sINDUS + sNOX + sRM + sRM2 + 
  sAGE + sLOG_DIS + sTAX + sPTRATIO + sLSTAT + sLSTAT2

# Set seed for reproducibility
set.seed(9111945)

# Installation of caret for building & evaluating Machine learning model
# Check if the required packages are installed, and install them if not
if (!require(caret)) install.packages("caret")
if (!require(e1071)) install.packages("e1071")
if (!require(nnet)) install.packages("nnet")
if (!require(randomForest)) install.packages("randomForest")
if (!require(tictoc)) install.packages("tictoc")

# Load the required libraries
library(caret)
library(tictoc)

# Cross-Validation Control Parameters
trainMeth <- trainControl(method = "cv", number = 10)

# Cross-Validation: Linear Regression Model
tic()
CVlinearModel <- train(
  model_formula,
  data = boston840s_clean, 
  method = "lm",
  trControl = trainMeth
)
toc()

linear_time <- toc()  # Store the time taken for linear regression

# Cross-Validation: Gaussian Process Regression Model
tic()
CVgaussModel <- train(
  model_formula,
  data = boston840s_clean, 
  method = "gaussprRadial", 
  scaled = FALSE,
  trControl = trainMeth
)
toc()

gauss_time <- toc()  # Store the time taken for Gaussian Process

# Cross-Validation: Neural Network Model
tic()
CVnnModel <- train(
  model_formula,
  data = boston840s_clean, 
  method = "nnet",
  linout = TRUE,
  trace = FALSE,
  trControl = trainMeth
)
toc()

nn_time <- toc()  # Store the time taken for Neural Network

# Extract Neural Network RMSE and R-squared
minIndex <- which.min(CVnnModel$results$RMSE)
CVnnRMSE <- CVnnModel$results$RMSE[minIndex]
CVnnRMSESD <- CVnnModel$results$RMSESD[minIndex]
CVnnRsquared <- CVnnModel$results$Rsquared[minIndex]
CVnnRsquaredSD <- CVnnModel$results$RsquaredSD[minIndex]

# Create Comparison Dataframe
model_comparison <- data.frame(
  Model = c("Linear Regression", "Gaussian Process", "Neural Network"),
  RMSE = c(
    CVlinearModel$results$RMSE, 
    CVgaussModel$results$RMSE, 
    CVnnRMSE
  ),
  RMSE_SD = c(
    CVlinearModel$results$RMSESD, 
    CVgaussModel$results$RMSESD, 
    CVnnRMSESD
  ),
  Rsquared = c(
    CVlinearModel$results$Rsquared, 
    CVgaussModel$results$Rsquared, 
    CVnnRsquared
  ),
  Rsquared_SD = c(
    CVlinearModel$results$RsquaredSD, 
    CVgaussModel$results$RsquaredSD, 
    CVnnRsquaredSD
  )
)

# Print model comparison
print(model_comparison)

# Visualize Variable Importance for each model
plot(varImp(CVlinearModel), main = "Linear Regression")
plot(varImp(CVgaussModel), main = "Gaussian Process")
plot(varImp(CVnnModel), main = "Neural Network")

# Residual Plots for each model

# Linear Regression Residuals
predictCMEDV_linear <- predict(CVlinearModel, boston840s_clean)
resid_linear <- boston840s_clean$CMEDV - predictCMEDV_linear
plot(predictCMEDV_linear, resid_linear, 
     main = "Linear Regression: Residuals vs Predicted", 
     xlab = "Predicted CMEDV", ylab = "Residuals")
abline(h = 0, col = "blue", lty = 5)

# Gaussian Process Residuals
predictCMEDV_gauss <- predict(CVgaussModel, boston840s_clean)
resid_gauss <- boston840s_clean$CMEDV - predictCMEDV_gauss
plot(predictCMEDV_gauss, resid_gauss, 
     main = "Gaussian Process: Residuals vs Predicted", 
     xlab = "Predicted CMEDV", ylab = "Residuals")
abline(h = 0, col = "brown", lty = 5)

# Neural Network Residuals
predictCMEDV_nn <- predict(CVnnModel, boston840s_clean)
resid_nn <- boston840s_clean$CMEDV - predictCMEDV_nn
plot(predictCMEDV_nn, resid_nn, 
     main = "Neural Network: Residuals vs Predicted", 
     xlab = "Predicted CMEDV", ylab = "Residuals")
abline(h = 0, col = "purple", lty = 5)

# Diagnostic Plots for Residuals
# ACF of Residuals
acf(resid_linear, main = "ACF of Linear Regression Residuals")
acf(resid_gauss, main = "ACF of Gaussian Process Residuals")
acf(resid_nn, main = "ACF of Neural Network Residuals")

# Create a dataframe of zeros for prediction
new_cases <- data.frame(
  sLOG_CRIM = 0, sINDUS = 0, sNOX = 0, sRM = 0, sRM2 = 0, 
  sAGE = 0, sLOG_DIS = 0, sTAX = 0, sPTRATIO = 0, sLSTAT = 0, sLSTAT2 = 0
)

# Debugging: Verify model results (since we were comparison error)
print("Linear Model Results:")
print(CVlinearModel$results)

print("Gaussian Process Model Results:")
print(CVgaussModel$results)

print("Neural Network Model Results:")
print(CVnnModel$results)

# Linear Regression Model
linear_r_squared <- CVlinearModel$results$Rsquared[1]
linear_r_squared_sd <- CVlinearModel$results$RsquaredSD[1]
linear_rmse <- CVlinearModel$results$RMSE[1]
linear_rmse_sd <- CVlinearModel$results$RMSESD[1]
linear_pred <- predict(CVlinearModel, new_cases)
linear_lower_pi <- linear_pred - 2 * linear_rmse
linear_upper_pi <- linear_pred + 2 * linear_rmse

# Gaussian Process Regression Model
gauss_r_squared <- CVgaussModel$results$Rsquared[1]
gauss_r_squared_sd <- CVgaussModel$results$RsquaredSD[1]
gauss_rmse <- CVgaussModel$results$RMSE[1]
gauss_rmse_sd <- CVgaussModel$results$RMSESD[1]
gauss_pred <- predict(CVgaussModel, new_cases)
gauss_lower_pi <- gauss_pred - 2 * gauss_rmse
gauss_upper_pi <- gauss_pred + 2 * gauss_rmse

# Neural Network Model
print("Neural Network Model Results:")
print(CVnnModel$results)

# Check Neural Network metrics
nn_r_squared <- CVnnModel$results$Rsquared[1]
nn_r_squared_sd <- CVnnModel$results$RsquaredSD[1]
nn_rmse <- CVnnModel$results$RMSE[1]
nn_rmse_sd <- CVnnModel$results$RMSESD[1]
nn_pred <- predict(CVnnModel, new_cases)
nn_lower_pi <- nn_pred - 2 * nn_rmse
nn_upper_pi <- nn_pred + 2 * nn_rmse

# Create Comprehensive Comparison Table
comprehensive_comparison <- data.frame(
  Model = c("Linear Regression", "Gaussian Process", "Neural Network"),
  R_squared = c(linear_r_squared, gauss_r_squared, nn_r_squared),
  R_squared_SD = c(linear_rmse_sd, gauss_rmse_sd, nn_rmse_sd),
  RMSE = c(linear_rmse, gauss_rmse, nn_rmse),
  RMSE_SD = c(linear_rmse_sd, gauss_rmse_sd, nn_rmse_sd),
  Prediction = c(
    as.numeric(linear_pred),
    as.numeric(gauss_pred),
    as.numeric(nn_pred)
  ),
  Lower_PI = c(
    as.numeric(linear_lower_pi),
    as.numeric(gauss_lower_pi),
    as.numeric(nn_lower_pi)
  ),
  Upper_PI = c(
    as.numeric(linear_upper_pi),
    as.numeric(gauss_upper_pi),
    as.numeric(nn_upper_pi)
  )
)

# Round the results for cleaner display
comprehensive_comparison[, 2:8] <- round(comprehensive_comparison[, 2:8], 4)

# Print the comprehensive comparison table
print(comprehensive_comparison)