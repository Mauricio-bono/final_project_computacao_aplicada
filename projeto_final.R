################################################################################
# Projeto Final - Classificação Temporal e Mitigação de Concept Drift em
#                 Sensores de Gás
#
# Dataset  : Gas Sensor Array Drift Dataset (Dataset/batch1.dat ... batch10.dat)
#
# Passo 1  : Carga e Estruturação dos Lotes
# Passo 2  : Análise Exploratória e Pré-processamento
# Passo 3  : Experimento de Referência (Linha de Base)
################################################################################

# Configuração do diretório de Trabalho (opcional)
# Se o RStudio abrir o arquivo/projeto na pasta que contém "Dataset", não é
# necessário. Caso contrário, descomente e troque pelo caminho do seu computador
#setwd("")

# Remoção de qualquer variável do ambiente (feita uma única vez, aqui)
rm(list=ls())

# Bibliotecas necessárias (o caret também utiliza os pacotes kernlab e MASS,
# que devem estar instalados: install.packages(c("caret", "ggplot2", "kernlab")))
library(caret)
library(ggplot2)

# Semente global. As rotinas aleatórias (validação cruzada interna do SVM)
# recebem ainda um set.seed(1) imediatamente antes de serem executadas, para
# que o resultado não dependa da ordem em que o código é rodado
set.seed(1)

################################################################################
# PASSO 1: CARGA E ESTRUTURAÇÃO DOS LOTES                                      #
################################################################################

################################################################################
# 1.1 CONFIGURAÇÕES

pastaDados        = "Dataset"
numeroLotes       = 10
numeroSensores    = 16
numeroAtributos   = 128

# Caminho dos arquivos na ordem cronológica (batch1, batch2, ..., batch10)
arquivos = file.path(pastaDados, sprintf("batch%d.dat", 1:numeroLotes))

# Verifica se todos os arquivos foram encontrados
if (!all(file.exists(arquivos))) {
  stop("Arquivos não encontrados: ",
       paste(arquivos[!file.exists(arquivos)], collapse = ", "))
}

# Nomes dos atributos: 8 características para cada um dos 16 sensores,
# na ordem informada na documentação do dataset (UCI)
caracteristicas = c("DR", "DRnorm",
                    "EMAi0.001", "EMAi0.01", "EMAi0.1",
                    "EMAd0.001", "EMAd0.01", "EMAd0.1")

nomesAtributos = paste0("S", rep(1:numeroSensores, each = 8), "_",
                        rep(caracteristicas, times = numeroSensores))

# Rótulos das classes (códigos 1 a 6 nos arquivos)
nomesClasses = c("Etanol", "Etileno", "Amonia",
                 "Acetaldeido", "Acetona", "Tolueno")

################################################################################
# 1.2 FUNÇÃO DE LEITURA DE UM LOTE

# Os arquivos estão no formato libsvm: "classe 1:valor 2:valor ... 128:valor"
# Por isso o read.csv não pode ser usado diretamente
lerLote = function(numeroLote) {
  
  # Lê as linhas do arquivo, ignorando linhas vazias
  linhas = trimws(readLines(arquivos[numeroLote]))
  linhas = linhas[linhas != ""]
  
  # Separa cada linha pelos espaços
  campos = strsplit(linhas, "[[:space:]]+")
  
  # O primeiro campo é a classe (caso venha como "classe;concentração",
  # a concentração é descartada)
  classes = as.integer(sub(";.*", "", sapply(campos, `[`, 1)))
  
  # Os demais campos são pares "indice:valor"
  valores = t(sapply(campos, function(linha) {
    pares   = linha[-1]
    indice  = as.integer(sub(":.*", "", pares))
    amostra = rep(NA_real_, numeroAtributos)
    amostra[indice] = as.numeric(sub(".*:", "", pares))
    amostra
  }))
  colnames(valores) = nomesAtributos
  
  # Monta o data frame com a identificação do lote
  data.frame(LOTE  = numeroLote,
             CLASS = factor(classes, levels = 1:6, labels = nomesClasses),
             valores,
             check.names = FALSE)
}

################################################################################
# 1.3 IMPORTAÇÃO DOS 10 LOTES

# Lista com um data frame por lote
lotes = lapply(1:numeroLotes, lerLote)
names(lotes) = paste0("Lote", 1:numeroLotes)

# Data frame único com todas as amostras
dados = do.call(rbind, lotes)
rownames(dados) = NULL

# A lista não será mais usada: para obter um lote use dados[dados$LOTE == k, ]
rm(lotes)

################################################################################
# 1.4 VERIFICAÇÃO DA ESTRUTURA

# Dimensões (esperado: 13910 amostras e 130 colunas)
dim(dados)

# Estrutura das primeiras colunas
str(dados[, 1:10])

# Valores ausentes
cat("Valores ausentes no dataset:", sum(is.na(dados)), "\n")

# Total de amostras por lote
table(dados$LOTE)

# Os dados NÃO são normalizados nem filtrados aqui: esses procedimentos devem
# ser ajustados somente com o treino de cada iteração temporal

################################################################################
# PASSO 2: ANÁLISE EXPLORATÓRIA E PRÉ-PROCESSAMENTO                            #
################################################################################

################################################################################
# 2.1 CONTAGEM DE AMOSTRAS E DISTRIBUIÇÃO DAS CLASSES POR LOTE

# Total de amostras por classe em cada lote
tabelaClasses = table(Lote = dados$LOTE, Classe = dados$CLASS)
tabelaClasses

# Percentual de amostras por classe em cada lote
round(prop.table(tabelaClasses, 1) * 100, 1)

# Razão entre a maior e a menor classe presente em cada lote (desbalanceamento)
# Classes com zero amostras (ex.: Tolueno em alguns lotes) são ignoradas
razaoDesbalanceamento = apply(tabelaClasses, 1, function(linha) {
  linha = linha[linha > 0]
  max(linha) / min(linha)
})
round(razaoDesbalanceamento, 2)

# Gráfico de barras: classes ao longo dos lotes
contagem = as.data.frame(tabelaClasses)
ggplot(contagem, aes(x = Lote, y = Freq, fill = Classe)) +
  geom_bar(stat = "identity", position = "dodge") +
  ggtitle("Amostras por classe em cada lote") +
  ylab("Número de amostras")

################################################################################
# 2.2 DESLOCAMENTO DAS DISTRIBUIÇÕES (LOTE 1 x DEMAIS)

# IMPORTANTE: a normalização e o PCA abaixo são estimados SOMENTE com o Lote 1
# e apenas aplicados aos demais lotes. Isso mostra o drift sem usar informação
# dos lotes futuros para ajustar o espaço de representação.

dadosLote1 = dados[dados$LOTE == 1, nomesAtributos]

# Atributos sem variância no Lote 1 quebram a normalização e o PCA
semVariancia = nomesAtributos[apply(dadosLote1, 2, sd) == 0]
atributos    = setdiff(nomesAtributos, semVariancia)
semVariancia

# Escore-Z com média e desvio padrão do Lote 1
normalizacaoLote1 = preProcess(dadosLote1[, atributos], method = c("center", "scale"))

# PCA estimado com o Lote 1 normalizado
pca = prcomp(predict(normalizacaoLote1, dadosLote1[, atributos]))

# Variância explicada pelas duas primeiras componentes
round(summary(pca)$importance[2, 1:2] * 100, 1)

# Projeta todos os lotes no espaço do Lote 1
projecao = predict(pca, predict(normalizacaoLote1, dados[, atributos]))
projecao = data.frame(LOTE = factor(dados$LOTE, levels = 1:10),
                      CLASS = dados$CLASS,
                      PC1 = projecao[, 1], PC2 = projecao[, 2])

# Lote 1 em comparação com alguns lotes avançados
lotesComparacao = c(1, 2, 5, 10)
ggplot(projecao[projecao$LOTE %in% lotesComparacao, ],
       aes(PC1, PC2, color = LOTE)) +
  geom_point(alpha = 0.4, size = 0.8) +
  ggtitle("Projeção PCA (ajustada no Lote 1)")

# Mesma projeção separando por lote e colorindo pela classe
ggplot(projecao, aes(PC1, PC2, color = CLASS)) +
  geom_point(alpha = 0.4, size = 0.6) +
  facet_wrap(~ LOTE) +
  ggtitle("Projeção PCA por lote (ajustada no Lote 1)")

# Densidade da primeira componente em cada lote
ggplot(projecao, aes(PC1, color = LOTE)) +
  geom_density() +
  ggtitle("Densidade de PC1 por lote")

# Distância do centro de cada lote ao centro do Lote 1 (medida resumo do drift)
centroLote1 = colMeans(projecao[projecao$LOTE == 1, c("PC1", "PC2")])
deslocamento = sapply(1:10, function(lote) {
  centro = colMeans(projecao[projecao$LOTE == lote, c("PC1", "PC2")])
  sqrt(sum((centro - centroLote1)^2))
})
names(deslocamento) = paste0("Lote", 1:10)
round(deslocamento, 2)

# Densidade de atributos individuais (os 4 primeiros do sensor 1)
atributosDensidade = nomesAtributos[1:4]
dadosDensidade = reshape(dados[, c("LOTE", atributosDensidade)],
                         direction = "long",
                         varying = atributosDensidade, v.names = "Valor",
                         timevar = "Atributo", times = atributosDensidade)
dadosDensidade$LOTE = factor(dadosDensidade$LOTE, levels = 1:10)
ggplot(dadosDensidade[dadosDensidade$LOTE %in% lotesComparacao, ],
       aes(Valor, color = LOTE)) +
  geom_density() +
  facet_wrap(~ Atributo, scales = "free") +
  ggtitle("Densidade dos atributos do Sensor 1")

rm(dadosLote1, normalizacaoLote1, pca, projecao, centroLote1, dadosDensidade,
   contagem, atributosDensidade, lotesComparacao, semVariancia, atributos)

################################################################################
# 2.3 ESCALA E DESBALANCEAMENTO: FUNÇÕES PARA CADA ITERAÇÃO TEMPORAL

# Nenhuma transformação é aplicada à base completa. As funções abaixo serão
# chamadas dentro de cada iteração (Passos 3 e 4): ajustam com o treino e
# apenas aplicam no teste.

# Escore-Z estimado somente com o treino e aplicado em treino e teste.
# Atributos constantes no treino são removidos nos dois conjuntos.
ajustarEscala = function(dadosTreinamento, dadosTeste) {
  constantes = apply(dadosTreinamento, 2, sd) == 0
  dadosTreinamento = dadosTreinamento[, !constantes, drop = FALSE]
  dadosTeste       = dadosTeste[, !constantes, drop = FALSE]
  
  parametros = preProcess(dadosTreinamento, method = c("center", "scale"))
  list(treinamento = predict(parametros, dadosTreinamento),
       teste       = predict(parametros, dadosTeste),
       parametros  = parametros)
}

# Pesos inversamente proporcionais à frequência de cada classe NO TREINO.
# Classes ausentes no treino ficam fora (o modelo não as conhece).
pesosClasses = function(rotulosTreinamento) {
  frequencia = table(rotulosTreinamento)
  frequencia = frequencia[frequencia > 0]
  pesos = sum(frequencia) / (length(frequencia) * frequencia)
  as.numeric(pesos[as.character(rotulosTreinamento)])
}

# Teste rápido das funções com o Lote 1 (treino) e o Lote 2 (teste)
treino = dados[dados$LOTE == 1, ]
teste  = dados[dados$LOTE == 2, ]
escala = ajustarEscala(treino[, nomesAtributos], teste[, nomesAtributos])

# No treino a média é 0 e o desvio é 1; no teste isso NÃO se repete (drift)
round(range(colMeans(escala$treinamento)), 3)
round(range(colMeans(escala$teste)), 3)

# Pesos do treino (classes menos frequentes recebem peso maior)
tapply(pesosClasses(treino$CLASS), treino$CLASS, mean)

rm(treino, teste, escala)

################################################################################
# PASSO 3: EXPERIMENTO DE REFERÊNCIA (LINHA DE BASE)                           #
################################################################################
# Treina exclusivamente com o Lote 1 e avalia nos Lotes 2 a 10 sequencialmente,
# SEM retreinamento.
# Classificadores: LDA (paramétrico, generativo, linear) e
#                  SVM RBF (não paramétrico, discriminativo)

################################################################################
# 3.1 FUNÇÃO DE AVALIAÇÃO (reutilizada no Passo 4)

# Calcula Acurácia e F1-Score Macro a partir das classes preditas e reais.
# O F1 macro é a média do F1 das classes que possuem amostras no teste
# (alguns lotes não têm todas as 6 classes, ex.: Tolueno nos Lotes 3, 4 e 5).
avaliar = function(predicao, real) {
  matriz = table(Predito = predicao, Real = real)
  
  vp = diag(matriz)                    # verdadeiros positivos por classe
  fp = rowSums(matriz) - vp            # falsos positivos por classe
  fn = colSums(matriz) - vp            # falsos negativos por classe
  
  f1       = ifelse(2*vp + fp + fn == 0, NA, 2*vp / (2*vp + fp + fn))
  presente = colSums(matriz) > 0
  
  list(acuracia = sum(vp) / sum(matriz),
       f1Macro  = mean(f1[presente]),
       f1Classe = f1,
       matriz   = matriz)
}

################################################################################
# 3.2 DADOS DE TREINAMENTO E TESTE

loteTreinamento = 1
lotesTeste      = 2:10

indicesTreinamento = dados$LOTE == loteTreinamento
indicesTeste       = dados$LOTE %in% lotesTeste

rotulosTreinamento = dados$CLASS[indicesTreinamento]
rotulosTeste       = dados$CLASS[indicesTeste]
lotesDoTeste       = dados$LOTE[indicesTeste]

# Total de amostras por classe no treinamento
table(rotulosTreinamento)

# Escore-Z estimado SOMENTE com o Lote 1 e apenas aplicado aos Lotes 2 a 10
escala = ajustarEscala(dados[indicesTreinamento, nomesAtributos],
                       dados[indicesTeste, nomesAtributos])
dadosTreinamento = escala$treinamento
dadosTeste       = escala$teste

################################################################################
# 3.3 TREINAMENTO (SOMENTE LOTE 1)

# LDA: sem hiperparâmetros
paramsLDA = trainControl(method = "none")

set.seed(1)
lda.modelo = train(dadosTreinamento,
                   rotulosTreinamento,
                   trControl = paramsLDA,
                   method = "lda")

# SVM RBF: C e sigma estimados por validação cruzada INTERNA, aplicada somente
# aos dados do Lote 1 (nenhuma amostra dos lotes futuros é utilizada)
paramsSVM = trainControl(method = "cv", number = 5)

set.seed(1)
svm.modelo = train(dadosTreinamento,
                   rotulosTreinamento,
                   trControl = paramsSVM,
                   tuneLength = 8,
                   method = "svmRadial")

# Hiperparâmetros escolhidos e acurácia da validação interna
svm.modelo$bestTune
max(svm.modelo$results$Accuracy)

################################################################################
# 3.4 TESTE NOS LOTES 2 A 10 (SEM RETREINAMENTO)

modelos = list("LDA" = lda.modelo, "SVM RBF" = svm.modelo)

resultado.baseline = data.frame()
resultado.f1Classe = data.frame()
matrizesConfusao   = list()

for (nomeModelo in names(modelos)) {
  
  # Predição de todos os lotes de teste com o MESMO modelo treinado no Lote 1
  predicao = predict(modelos[[nomeModelo]], dadosTeste)
  
  for (lote in lotesTeste) {
    selecao = lotesDoTeste == lote
    res = avaliar(predicao[selecao], rotulosTeste[selecao])
    
    resultado.baseline = rbind(resultado.baseline,
                               data.frame(Estrategia    = "Linha de Base",
                                          Classificador = nomeModelo,
                                          LoteTeste     = lote,
                                          Acuracia      = res$acuracia,
                                          F1Macro       = res$f1Macro))
    
    resultado.f1Classe = rbind(resultado.f1Classe,
                               data.frame(Estrategia    = "Linha de Base",
                                          Classificador = nomeModelo,
                                          LoteTeste     = lote,
                                          Classe        = names(res$f1Classe),
                                          F1            = as.numeric(res$f1Classe)))
    
    matrizesConfusao[[paste("Linha de Base", nomeModelo, lote, sep = "|")]] = res$matriz
  }
}

# Resultados por lote
resultado.baseline

################################################################################
# 3.5 DEGRADAÇÃO TEMPORAL

ggplot(resultado.baseline, aes(LoteTeste, Acuracia, color = Classificador)) +
  geom_line() + geom_point() +
  scale_x_continuous(breaks = lotesTeste) +
  ylim(0, 1) +
  ggtitle("Linha de Base: Acurácia por lote (treino no Lote 1)")

ggplot(resultado.baseline, aes(LoteTeste, F1Macro, color = Classificador)) +
  geom_line() + geom_point() +
  scale_x_continuous(breaks = lotesTeste) +
  ylim(0, 1) +
  ggtitle("Linha de Base: F1-Score Macro por lote (treino no Lote 1)")

# Matriz de confusão do primeiro e do último lote (SVM RBF)
matrizesConfusao[["Linha de Base|SVM RBF|2"]]
matrizesConfusao[["Linha de Base|SVM RBF|10"]]

# Salva os resultados para os gráficos e tabelas do relatório
save(resultado.baseline, resultado.f1Classe, matrizesConfusao,
     file = "resultado.baseline")

rm(escala, dadosTreinamento, dadosTeste, modelos, predicao, selecao, res)
