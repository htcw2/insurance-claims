library(MASS)
library(dplyr)
library(ggplot2)
library(randomForest)
library(nnet)
claims <- read.csv("Insurance claims data.csv", header = TRUE)
str(claims)
cat("Missing values:", sum(is.na(claims)), "\n")
claims$claim_status <- as.factor(claims$claim_status)
claims$segment <- as.factor(claims$segment)
claims$region_code <- as.factor(claims$region_code)
claims$transmission_type <- as.factor(claims$transmission_type)
claims$is_esc <- as.factor(claims$is_esc)
table(claims$claim_status)
prop.table(table(claims$claim_status))
p1 <- claims %>% group_by(segment) %>%summarise(claim_rate =
                                                  mean(claim_status == "1"), .groups = "drop") %>% ggplot(aes(x = segment, y =
                                                                                                                claim_rate)) + geom_col(fill = "steelblue") + labs(title = "Claim Rate by Vehicle
Segment", x = "Vehicle Segment", y = "Claim Proportion") + theme_minimal()
print(p1)
p2 <- ggplot(claims, aes(x = subscription_length, fill = claim_status)) +
  geom_density(alpha = 0.5) + labs(title = "Subscription Length by Claim Status", x
                                   = "Subscription Length", y = "Density") + theme_minimal()
print(p2)
p3 <- ggplot(claims, aes(x = claim_status, y = vehicle_age, fill = claim_status)) +
  geom_boxplot(alpha = 0.7) + labs(title = "Vehicle Age by Claim Status", x = "Claim
Status (0 = No, 1 = Yes)", y = "Vehicle Age") + theme_minimal()
print(p3)
n <- nrow(claims)
set.seed(6100)
ntest <- trunc(n / 5)
testid <- sample(1:n, ntest)
train.data <- claims[-testid, ]
test.data <- claims[testid, ]
test.Y <- test.data$claim_status
results_list <- list()
eval_metrics <- function(model_name, pred_class, actual_class, probs) {
  cat("==================================================\n")
  cat("Model:", model_name, "\n")
  cm <- table(Predicted = pred_class, Actual = actual_class)
  print(cm)
  
  acc <- mean(pred_class == actual_class)
  tp <- sum(pred_class == "1" & actual_class == "1")
  fp <- sum(pred_class == "1" & actual_class == "0")
  fn <- sum(pred_class == "0" & actual_class == "1")
  recall <- ifelse((tp + fn) == 0, 0, tp / (tp + fn))
  precision <- ifelse((tp + fp) == 0, 0, tp / (tp + fp))
  f1 <- ifelse((precision + recall) == 0, 0, 2 * precision * recall / (precision + recall))
  brier <- mean((probs - as.numeric(as.character(actual_class)))^2)
  
  cat(sprintf("Accuracy: %.4f | Recall: %.4f | Precision: %.4f | F1: %.4f |
Brier: %.4f\n\n",
              acc, recall, precision, f1, brier))
  
  data.frame(
    Model = model_name,
    Accuracy = round(acc, 4),
    Recall = round(recall, 4),
    Precision = round(precision, 4),
    F1 = round(f1, 4),
    Brier = round(brier, 4)
  )
}
glm.fit <- glm(claim_status ~ ., family = binomial, data = train.data)
glm.step <- stepAIC(glm.fit, trace = FALSE)
summary(glm.step)
glm.probs <- predict(glm.step, newdata = test.data, type = "response")
glm.pred.05 <- rep("0", nrow(test.data))
glm.pred.05[glm.probs > 0.5] <- "1"
results_list[[1]] <- eval_metrics("GLM stepAIC (cutoff = 0.50)", glm.pred.05,
                                  test.Y, glm.probs)
glm.pred.08 <- rep("0", nrow(test.data))
glm.pred.08[glm.probs > 0.08] <- "1"
results_list[[2]] <- eval_metrics("GLM stepAIC (cutoff = 0.08)", glm.pred.08,
                                  test.Y, glm.probs)
lda.fit <- lda(claim_status ~ . - region_density, data = train.data)
lda.out <- predict(lda.fit, newdata = test.data)
lda.probs <- lda.out$posterior[, "1"]
lda.pred.08 <- rep("0", nrow(test.data))
lda.pred.08[lda.probs > 0.08] <- "1"
results_list[[3]] <- eval_metrics("LDA (cutoff = 0.08)", lda.pred.08, test.Y,
                                  lda.probs)
set.seed(6100)
rf.fit <- randomForest(
  claim_status ~ .,
  data = train.data,
  mtry = 3,
  ntree = 150,
  nodesize = 50,
  importance = TRUE
)
print(rf.fit)
varImpPlot(rf.fit, main = "Random Forest Variable Importance")
rf.probs <- predict(rf.fit, newdata = test.data, type = "prob")[, "1"]
rf.pred.08 <- rep("0", nrow(test.data))
rf.pred.08[rf.probs > 0.08] <- "1"
results_list[[4]] <- eval_metrics("Random Forest (cutoff = 0.08)", rf.pred.08, test.Y,
                                  rf.probs)
x.all <- model.matrix(claim_status ~ . - 1, data = claims)
x.train <- scale(x.all[-testid, ])
x.test <- scale(x.all[testid, ],
                center = attr(x.train, "scaled:center"),
                scale = attr(x.train, "scaled:scale"))
y.train.num <- as.numeric(as.character(train.data$claim_status))
set.seed(6100)
nn.fit <- nnet( x= x.train, y= y.train.num, size= 10, decay = 0.01, maxit = 200,
                entropy = TRUE, trace = FALSE)
nn.probs <- as.vector(predict(nn.fit, newdata = x.test, type = "raw"))
nn.pred.08 <- rep("0", nrow(test.data))
nn.pred.08[nn.probs > 0.08] <- "1"
results_list[[5]] <- eval_metrics("Neural Net nnet (cutoff = 0.08)", nn.pred.08,
                                  test.Y, nn.probs)
comparison_table <- do.call(rbind, results_list)
cat("================ FINAL MODEL COMPARISON ================\n")
print(comparison_table, row.names = FALSE)
library(hnp)
set.seed(6100)
hnp(glm.step, sim = 19, conf = 0.95, main = "Half-Normal Plot for GLM
(stepAIC)")
n0 <- sum(train.data$claim_status == "0")
n1 <- sum(train.data$claim_status == "1")
set.seed(6100)
rf.bal <- randomForest(
  claim_status ~ .,
  data = train.data,
  mtry = 3,
  ntree = 150,
  nodesize = 50,
  sampsize = c("0" = min(n0, 2500), "1" = min(n1, 2500)),
  importance = TRUE
)
rf.bal.probs <- predict(rf.bal, newdata = test.data, type = "prob")[, "1"]
rf.bal.pred.08 <- rep("0", nrow(test.data))
rf.bal.pred.08[rf.bal.probs > 0.08] <- "1"
res_rf_bal <- eval_metrics("Random Forest Balanced (cutoff = 0.08)",
                           rf.bal.pred.08, test.Y, rf.bal.probs)
cutoffs <- c(0.05, 0.08, 0.10)
cutoff_df <- do.call(rbind, lapply(cutoffs, function(ct) {
  pred_ct <- ifelse(glm.probs > ct, "1", "0")
  eval_metrics(paste0("GLM stepAIC (cutoff = ", sprintf("%.2f", ct), ")"),
               pred_ct, test.Y, glm.probs)
}))
full_comparison <- rbind(comparison_table, res_rf_bal, cutoff_df)
print(full_comparison, row.names = FALSE) 
