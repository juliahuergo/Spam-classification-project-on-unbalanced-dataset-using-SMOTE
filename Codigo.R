#################################APARTADO 1#################################

#Instalamos y cargamos la librería kernlab
install.packages("kernlab")
library(kernlab)

#Obtenemos el dataset
data("spam")

#Podemos resumir la información del dataset de diferentes formas:
spam #lo imprimimos entero
head(spam) #primeras filas del dataset
str(spam) #estructura del dataset
table(spam$type) #vemos cuántos correos son spam y no spam

data.frame(
  var = names(spam),
  clase = sapply(spam, \(x) class(x)[1]),
  min = sapply(spam, \(x) if(is.numeric(x)) signif(min(x),3) else NA),
  max = sapply(spam, \(x) if(is.numeric(x)) signif(max(x),3) else NA),
  row.names = NULL
) #dataframe con las variables, su clase y sus valores min y max


#Representación del desbalance de los datos
library(ggplot2)

df <- as.data.frame(table(spam$type))
colnames(df) <- c("clase", "n")

ggplot(df, aes(x = clase, y = n, fill = clase)) +
  geom_col(width = 0.4) +
  scale_fill_manual(values = c("nonspam" = "forestgreen", "spam" = "red3")) +
  labs(title = "Desbalance de clases (spam)",
       x = "Clase", y = "Número de emails") +
  theme_bw(base_size = 24) +
  theme_minimal(base_size = 30) +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
          legend.position = "none",
)


#################################APARTADO 2#################################

#Instalamos y cargamos la librería caret
install.packages("caret")
library(caret)

#Fijamos la semilla para que cuando se ejecute el código se den siempre los mismos datos y resultados
set.seed(123) #123 hace que se congele la aleatoriedad

#Creamos la partición de los datos
indice <- createDataPartition(
  y = spam$type,    #la variable objetivo (spam/no spam)
  p = 0.7,          #la proporción de datos para entrenamiento (el resto para validación)
  list = FALSE      #para obtener una matriz simple y no una lista compleja
)

#Asignamos los datos a los conjuntos "train" (entrenamiento) y "test" (validación)
train <- spam[indice, ]
test <- spam[-indice, ]

#Comprobamos que la partición se haya hecho correctamente
print("Proporción Original:")
prop.table(table(spam$type))

print("Proporción en Entrenamiento (Debe ser idéntica a la original):")
prop.table(table(train$type))

print("Proporción en Validación (Debe ser idéntica a la original):")
prop.table(table(test$type))


#################################APARTADO 3#################################

#Gráfico para pre-visualizar la dispersión de datos spam y nonspam
library(ggplot2)
X <- spam[, setdiff(names(spam), "type")]  # solo predictores
pca <- prcomp(X, center = TRUE, scale. = TRUE)

dfp <- data.frame(PC1 = pca$x[,1], PC2 = pca$x[,2], type = spam$type)

ggplot(dfp, aes(PC1, PC2, color = type)) +
  geom_point(alpha = 0.3, size = 2) +
  scale_color_manual(values = c(spam = "red", nonspam = "blue")) +
  labs(title = "Visualización de la separación: Spam vs Nonspam") +
  theme_bw(base_size = 24) +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"),
        legend.position = "bottom") +
  guides(color = guide_legend(override.aes = list(alpha = 1, size = 5)))


#Instalamos y cargamos librería MASS
install.packages("MASS")
library("MASS")

#Construimos el modelo
#fórmula: type ~ . (significa que lo que quiero predecir es type únicamente)
#data = train (sólo utilizamos el conjunto de entrenamiento)
modelo_lda <- lda(type ~ ., data = train)

#Interpretamos el modelo
print(modelo_lda)


#################################APARTADO 5#################################

#Instalamos y cargamos librería smotefamily
install.packages("smotefamily")
library(smotefamily)

#Preparamos los datos para SMOTE
#La función smote de este paquete requiere separar la variable objetivo (Y) del resto (X)
#La variable Y, o type, es la de la última columna (58)
datos_X <- train[,-58] #todas las columnas menos la última
datos_Y <- train$type

#Aplicamos SMOTE
#k=5 es el estándar, significa que mira 5 vecinos del dato seleccionado
#dup_size=1 crea 1 copia sintética por cada correo spam original
resultado_smote <- SMOTE(X = datos_X, target = datos_Y, K = 5, dup_size = 1)

#Guardamos el dataset balanceado
datos_balanceados <- resultado_smote$data

#Renombramos la columna 'class' (creada por la librería) a 'type' (la original)
colnames(datos_balanceados)[58] <- "type"

#Comprobamos que la variable type sea una categoría (factor)
datos_balanceados$type <- as.factor(datos_balanceados$type)

#Comprobamos la nueva proporción spam:nonspam tras el balanceo
print("Proporciones después de SMOTE")
print(table(datos_balanceados$type))

#Construimos el modelo LDA sobre los datos balanceados
modelo_lda_smote <- lda(type ~ ., data = datos_balanceados)
print(modelo_lda_smote)


#################################APARTADO 6#################################

#Cargamos la librería caret
library(caret)

#Predicciones del modelo original (datos no balanceados)
pred_original <- predict(modelo_lda, test)
matriz_original <- confusionMatrix(pred_original$class, test$type, positive = "spam")

#Predicciones del modelo tras el balanceo de datos con SMOTE
pred_smote <- predict(modelo_lda_smote, test)
matriz_smote <- confusionMatrix(pred_smote$class, test$type, positive = "spam")

#Comparación final (resultados)
print("--- RESULTADOS MODELO 1 (ORIGINAL) ---")
print(matriz_original$byClass[c("Sensitivity", "Specificity", "Balanced Accuracy")])

print("------------------------------------------------")

print("--- RESULTADOS MODELO 2 (SMOTE) ---")
print(matriz_smote$byClass[c("Sensitivity", "Specificity", "Balanced Accuracy")])


#Matrices de confusión
#Instalamos, si es necesario, y cargamos la librería gráfica ggplot2
if(!require(ggplot2)) install.packages("ggplot2")
library(ggplot2)

#Creamos la función que las dibuja
dibujar_matriz <- function(matriz_caret, titulo) {
  
  # Convertimos los datos de la matriz a un formato apropiado para ggplot
  datos_plot <- as.data.frame(matriz_caret$table)
  
  datos_plot$Porcentaje <- sprintf("%.1f%%", 100 * datos_plot$Freq / sum(datos_plot$Freq))
  
  # Hacemos el gráfico
  ggplot(datos_plot, aes(x = Reference, y = Prediction, fill = Freq)) +
    geom_tile(width = 0.9, height = 0.9) + # Dibuja los cuadrados
    geom_text(aes(label = Porcentaje), size = 22, color = "white", fontface = "bold") + # Pone los números
    scale_fill_gradient(low = "#FF9999", high = "#009E73") + # Colores (Rojo a Verde)
    labs(title = titulo, x = "Realidad (Reference)", y = "Predicción del Modelo") +
    theme_bw(base_size = 22) +
    theme(plot.title = element_text(hjust = 0.5, size = 20, face = "bold"),
          axis.title = element_text(face = "bold"),
          legend.position = "none",
          panel.grid = element_blank(),
          panel.border = element_blank())+ 
    coord_fixed() #cuadrados perfectos
}

#Generamos las dos matrices de confusión

#Gráfico del Modelo 1 (Original)
print(dibujar_matriz(matriz_original, "Matriz de Confusión: Modelo ORIGINAL"))

#Gráfico del Modelo 2 (SMOTE)
print(dibujar_matriz(matriz_smote, "Matriz de Confusión: Modelo con SMOTE"))