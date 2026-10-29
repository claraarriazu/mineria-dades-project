# ==============================================================================
# [MEMD] KNN.R
# Script Guia para KNN Clasificador y KNN Regresor
# 
# ==============================================================================


library(ISLR)
library(vcd)
library(caret)
library(pROC) ### Para calculos de la ROC

###KNN-Clasificador

data("Caravan")
help("Caravan")
summary(Caravan)
str(Caravan)
plot(Caravan$Purchase)
(table(as.character(Caravan$Purchase))/sum(table(as.character(Caravan$Purchase))))*100
# Estandarización de la DATA
Caravan_stand <- scale(Caravan[, -86])
# División del TRAIN & TEST
set.seed(1)
muestra <- sample(1:nrow(Caravan), size = nrow(Caravan)/3)
train<-data.frame(Caravan_stand[-muestra,])
test<-data.frame(Caravan_stand[muestra,])
cl<-Caravan$Purchase[-muestra]

### Estrategia Sencilla
##Modelo con K=5
modelo_knn5 <- knn3(train,cl,k=5)
prediccion<-predict(modelo_knn5,test,type="class")
prediccion2<-predict(modelo_knn5,test,type="prob")
matriz_confusion5 <- table(clase_predicha = prediccion, 
                          clase_real = Caravan[muestra, "Purchase"])
matriz_confusion5
##Modelo con K=1
modelo_knn1 <- knn3(train,cl,k=1)
prediccion<-predict(modelo_knn1,test,type="class")
matriz_confusion1 <- table(clase_predicha = prediccion, 
                          clase_real = Caravan[muestra, "Purchase"])
matriz_confusion5
matriz_confusion1

accuracy1 <- sum(diag(matriz_confusion1))/length(Caravan[muestra,"Purchase"])
sprintf("Accuracy1: %.2f%%", accuracy1*100)

accuracy5 <- sum(diag(matriz_confusion5))/length(Caravan[muestra,"Purchase"])
sprintf("Accuracy5: %.2f%%", accuracy5*100)


##### Usando library CARET 
train <- Caravan[-muestra, ]
test <- Caravan[muestra, ]
preProcValues <- preProcess(train, method = c("center", "scale"))
trainTransformed <- predict(preProcValues, train)
testTransformed <- predict(preProcValues, test)
ctrl <- trainControl(method="repeatedcv",repeats = 3,classProbs=TRUE,summaryFunction = twoClassSummary)
knnModel <- train(
  Purchase ~ ., 
  data = trainTransformed, 
  method = "knn", 
  trControl = trainControl(method = "cv"), 
  tuneGrid = data.frame(k = c(3,5,7)))

knnModel
plot(knnModel)

best_model<- knn3(
  Purchase ~ .,
  data = trainTransformed,
  k = knnModel$bestTune$k
)
best_model
predictions <- predict(best_model, testTransformed,type = "class")
predictions2 <- predict(best_model, testTransformed,type = "prob")
# Calculate confusion matrix
help("confusionMatrix")

cm <- confusionMatrix(predictions, testTransformed$Purchase, positive ="Yes" )
cm
data.frame(Accuracy = cm$overall["Accuracy"],
           Sensitivity = cm$byClass["Sensitivity"],
           Specificity = cm$byClass["Specificity"])

a<-roc(testTransformed$Purchase, as.data.frame(predictions2)[, "Yes"], plot = TRUE)
a$auc

### CON ROC como KPI para la selección de K

knnModel2 <- train(
  Purchase ~ ., 
  data = trainTransformed, 
  method = "knn", 
  trControl = ctrl,          
  metric = "ROC",            
  tuneGrid = data.frame(k = c(3, 5, 7))
)
knnModel2
plot(knnModel2)
best_model2<- knn3(
  Purchase ~ .,
  data = trainTransformed,
  k = knnModel$bestTune$k
)
best_model2

predictions <- predict(best_model2, newdata = testTransformed, type = "prob")
# Graficamos usando la columna "Yes" (clase positiva de Caravan)
roc(
  response = testTransformed$Purchase, 
  predictor = predictions[, "Yes"], 
  plot = TRUE, 
  print.auc = TRUE, 
  col = "darkgreen", 
  lwd = 2
)
#####OPCION MAS AVANZADA###############

train <- Caravan[-muestra, ]
test <- Caravan[muestra, ]

preProcValues <- preProcess(train, method = c("center", "scale"))
trainTransformed <- predict(preProcValues, train)
testTransformed <- predict(preProcValues, test)

ctrl <- trainControl(
  method = "repeatedcv",
  repeats = 3,
  classProbs = TRUE,
  summaryFunction = twoClassSummary
)

knnModel <- train(
  Purchase ~ ., 
  data = trainTransformed, 
  method = "knn", 
  trControl = ctrl,          
  metric = "ROC",            
  # Probamos todos los K impares del 1 al 25 para ver la tendencia completa
  tuneGrid = data.frame(k = seq(1, 25, by = 2)) 
)
# Mostrar cuál fue el mejor K según el AUC-ROC
print(knnModel)

# El gráfico ahora mostrará una curva detallada de cómo sube o baja el ROC según K
plot(knnModel)

# =====================================================================
# EVALUACIÓN FINAL EN TEST
# =====================================================================
predictions <- predict(knnModel, newdata = testTransformed, type = "prob")

# Curva ROC final en el set de prueba con el K óptimo seleccionado
objeto_roc <- roc(
  response = testTransformed$Purchase, 
  predictor = predictions[, "Yes"], 
  plot = TRUE, 
  print.auc = TRUE, 
  col = "darkblue", 
  lwd = 2,
  main = paste("Curva ROC - Mejor K =", knnModel$bestTune$k)
)
##### CON TUNELENGTH
###tuneLength es una excelente alternativa porque no necesitas adivinar los valores de k. 
# R se encarga de calcular y probar automáticamente una cantidad de combinaciones óptimas
# (en este caso, 10 valores de k distintos) por ti.

train <- Caravan[-muestra, ]
test <- Caravan[muestra, ]

preProcValues <- preProcess(train, method = c("center", "scale"))
trainTransformed <- predict(preProcValues, train)
testTransformed <- predict(preProcValues, test)
ctrl <- trainControl(
  method = "repeatedcv",
  repeats = 3,
  classProbs = TRUE,
  summaryFunction = twoClassSummary
)
# =====================================================================
# ENTRENAMIENTO: Usando tuneLength en lugar de tuneGrid
# =====================================================================
knnModel <- train(
  Purchase ~ ., 
  data = trainTransformed, 
  method = "knn", 
  trControl = ctrl,          
  metric = "ROC",            
  tuneLength = 10            # <- CORRECCIÓN: R elegirá automáticamente 10 valores de k para probar
)

# Mostrar el resultado y el gráfico generado automáticamente por caret
print(knnModel)
plot(knnModel)
# =====================================================================
# EVALUACIÓN FINAL
# =====================================================================
predictions <- predict(knnModel, newdata = testTransformed, type = "prob")

roc(
  response = testTransformed$Purchase, 
  predictor = predictions[, "Yes"], 
  plot = TRUE, 
  print.auc = TRUE, 
  col = "purple", 
  lwd = 2,
  main = paste("Curva ROC usando tuneLength (Mejor K =", knnModel$bestTune$k, ")")
)


#################### REGRESION ###############################
### KNN REGRESSION
library(MASS)
data(Boston)
str(Boston)
help(Boston)
##Partición de Data usando library(caret)

set.seed(1)
inTraining <- createDataPartition(Boston$medv, p = .80, list = FALSE)
training <- Boston[inTraining,]
testing  <- Boston[-inTraining,]
set.seed(1)
model3 <- train(
  medv ~ .,
  data = training,
  method = 'knn',
  preProcess = c("center", "scale")
)
model3
###
test.features = subset(testing, select=-c(medv))
test.target = subset(testing, select=medv)[,1]

predictions = predict(model3, newdata = test.features)
# RMSE
sqrt(mean((test.target - predictions)^2))
# R2
cor(test.target, predictions) ^ 2
### Si agregamos cross-validation
ctrl <- trainControl(
  method = "cv",
  number = 10)

model4 <- train(
  medv ~ .,
  data = training,
  method = 'knn',
  preProcess = c("center", "scale"),
  trControl = ctrl
)
model4
test.features = subset(testing, select=-c(medv))
test.target = subset(testing, select=medv)[,1]
predictions = predict(model4, newdata = test.features)

# RMSE
sqrt(mean((test.target - predictions)^2))

##Tunning the model (GridSearch for k)
set.seed(1)

tuneGrid <- expand.grid(
  k = seq(5, 9, by = 1)
)

model5 <- train(
  medv ~ .,
  data = training,
  method = 'knn',
  preProcess = c("center", "scale"),
  trControl = ctrl,
  tuneGrid = tuneGrid
)
model5
plot(model5)
#### MODELO MAS DETALLADO, incluye cv"

# 1. PARTICIÓN DE DATOS (80% entrenamiento, 20% prueba)
inTraining <- createDataPartition(Boston$medv, p = .80, list = FALSE)
training <- Boston[inTraining,]
testing  <- Boston[-inTraining,]

# 2. CONFIGURACIÓN DEL CONTROL: Validación Cruzada de 10 pliegues repetida 3 veces
ctrl <- trainControl(
  method = "repeatedcv", # CORRECCIÓN: Habilita la validación cruzada repetida
  number = 10,           # K = 10 pliegues
  repeats = 3            # Número de repeticiones = 3
)
# =====================================================================
# ENFOQUE 1: Usando TUNEGRID (Búsqueda manual de K)
# =====================================================================
grid_k <- expand.grid(k = seq(1, 15, by = 1))

model_grid <- train(
  medv ~ .,
  data = training,
  method = 'knn',
  preProcess = c("center", "scale"),
  trControl = ctrl,
  metric = "RMSE",           
  tuneGrid = grid_k
)
print("--- RESULTADOS CON TUNEGRID (REPEATED CV) ---")
print(model_grid)
plot(model_grid, main = "RMSE usando TuneGrid (10-fold CV, 3 Reps)")
# =====================================================================
# ENFOQUE 2: Usando TUNELENGTH (Búsqueda automática de Caret)
# =====================================================================
model_length <- train(
  medv ~ .,
  data = training,
  method = 'knn',
  preProcess = c("center", "scale"),
  trControl = ctrl,
  metric = "RMSE",           
  tuneLength = 10            
)

print("--- RESULTADOS CON TUNELENGTH (REPEATED CV) ---")
print(model_length)
plot(model_length, main = "RMSE usando TuneLength (10-fold CV, 3 Reps)")
# =====================================================================
# 3. PREDICCIONES Y EVALUACIÓN FINAL EN EL SET DE TEST
# =====================================================================
test.features = subset(testing, select = -c(medv))
test.target = subset(testing, select = medv)[, 1]

# Seleccionamos el modelo entrenado con tuneGrid para las predicciones
predictions = predict(model_grid, newdata = test.features)
# Calculamos el RMSE final real en el conjunto de prueba externo
rmse_final <- sqrt(mean((test.target - predictions)^2))
cat("\n======================================================\n")
cat("El RMSE real obtenido en el conjunto de prueba es:", round(rmse_final, 4), "\n")
cat("======================================================\n")


###################################################################
###################################################################

### KNN con Predictores MIXTOS
# ==============================================================================

## Cargamos los paquetes necesarios
#install.packages("VIM")
library(VIM)


# Cargamos la base de datos necesarios

dd <- read.table("credscoClean.csv",header = T,sep=";",stringsAsFactors=TRUE)
summary(dd)
dd[3310,1]<-"positiu"
test <- sample(1:nrow(dd), size = nrow(dd)/3)
dataTrain <- dd[-test,]
dataTest <- dd[test,]


# Creamos unos data frame auxiliares
aux <- dd
aux[test, 1] <- NA
summary(aux)

result <- kNN(aux,k=3,variable="Dictamen")
table(result$Dictamen[test], dd$Dictamen[test])
table(result[test,1], dd[test,1])


result<-kNN(aux, variable = "Dictamen", weightDist = T)
table(result$Dictamen[test], dd$Dictamen[test])


#regression
aux<-dd
aux[test,2]<-NA
result<-kNN(aux, k=1,variable = "Antiguedad.Trabajo", weightDist = T)

plot(result[test,2], dd[test,2])
plot(result[test,2]- dd[test,2])


y<-dd[test,2]
yp<-result[test,2]
e1<-(y-yp)^2
e2<-abs(y-yp)
summary(e1)
summary(e2)
hist(e2)
plot(density(e2))
densityplot(e2)
mse<-sum((y-yp)^2)/(length(y))
rmse<-sqrt(mse)


