################################################################################
# Projeto Final - Classificação Temporal e Mitigação de Concept Drift em
#                 Sensores de Gás
#
# Dataset  : Gas Sensor Array Drift Dataset (Dataset/batch1.dat ... batch10.dat)
#
# Passo 1  : Carga e Estruturação dos Lotes
# Passo 2  : Análise Exploratória e Pré-processamento
# Passo 3  : Experimento de Referência (Linha de Base)
# Passo 4  : Validação por Forward Chaining (Avaliação Adaptativa)
# Passo 5  : Avaliação de Modelos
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

# Monta a matriz de confusão (linhas = predito, colunas = real) e calcula as
# métricas globais e por classe. As médias macro consideram somente as
# classes com amostras no teste (alguns lotes não têm todas as 6 classes,
# ex.: Tolueno nos Lotes 3, 4 e 5).
avaliar = function(predicao, real) {
  # Garante a matriz 6 x 6 mesmo quando o modelo foi treinado sem alguma classe
  # (no Passo 4 o treino com os Lotes 3, 4 ou 5 isolados não possui Tolueno)
  predicao = factor(predicao, levels = nomesClasses)
  real     = factor(real, levels = nomesClasses)

  matriz = table(Predito = predicao, Real = real)
  
  vp = diag(matriz)                    # verdadeiros positivos por classe
  fp = rowSums(matriz) - vp            # falsos positivos por classe
  fn = colSums(matriz) - vp            # falsos negativos por classe
  n  = sum(matriz)
  
  suporte  = colSums(matriz)           # amostras reais de cada classe
  presente = suporte > 0

  # Classe presente mas nunca predita: precisão 0 (convenção usual).
  # Classes sem amostras no teste ficam com NA (as métricas não se aplicam).
  precisao = ifelse(vp + fp == 0, 0, vp / (vp + fp))
  recall   = vp / suporte
  f1       = 2*vp / (2*vp + fp + fn)
  precisao[!presente] = NA
  recall[!presente]   = NA
  f1[!presente]       = NA

  # Kappa de Cohen: acurácia corrigida pela concordância esperada ao acaso
  acuracia = sum(vp) / n
  acaso    = sum(rowSums(matriz) * colSums(matriz)) / n^2
  
  list(acuracia      = acuracia,
       precisaoMacro = mean(precisao[presente]),
       recallMacro   = mean(recall[presente]),     # = acurácia balanceada
       f1Macro       = mean(f1[presente]),
       kappa         = (acuracia - acaso) / (1 - acaso),
       classes       = data.frame(Classe   = nomesClasses,
                                  Suporte  = as.numeric(suporte),
                                  Precisao = as.numeric(precisao),
                                  Recall   = as.numeric(recall),
                                  F1       = as.numeric(f1)),
       matriz        = matriz)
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

resultado.baseline  = data.frame()
resultado.porClasse = data.frame()
matrizesConfusao    = list()

for (nomeModelo in names(modelos)) {
  
  # Predição de todos os lotes de teste com o MESMO modelo treinado no Lote 1
  predicao = predict(modelos[[nomeModelo]], dadosTeste)

  # Tempo de treinamento em segundos (no SVM inclui a validação cruzada).
  # Como o mesmo modelo serve a todos os lotes, o valor se repete
  tempoTreino = modelos[[nomeModelo]]$times$everything[["elapsed"]]
  
  for (lote in lotesTeste) {
    selecao = lotesDoTeste == lote
    res = avaliar(predicao[selecao], rotulosTeste[selecao])
    
    resultado.baseline = rbind(resultado.baseline,
                               data.frame(Estrategia     = "Linha de Base",
                                          Classificador  = nomeModelo,
                                          LoteTeste      = lote,
                                          Acuracia       = res$acuracia,
                                          PrecisaoMacro  = res$precisaoMacro,
                                          RecallMacro    = res$recallMacro,
                                          F1Macro        = res$f1Macro,
                                          Kappa          = res$kappa,
                                          LotesTreino    = "1",
                                          AmostrasTreino = sum(indicesTreinamento),
                                          TempoTreino    = tempoTreino))
    
    resultado.porClasse = rbind(resultado.porClasse,
                                data.frame(Estrategia    = "Linha de Base",
                                           Classificador = nomeModelo,
                                           LoteTeste     = lote,
                                           res$classes))
    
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
save(resultado.baseline, resultado.porClasse, matrizesConfusao,
     file = "resultado.baseline")

rm(escala, dadosTreinamento, dadosTeste, modelos, predicao, selecao, res,
   tempoTreino)

################################################################################
# PASSO 4: VALIDAÇÃO POR FORWARD CHAINING (AVALIAÇÃO ADAPTATIVA)               #
################################################################################
# Em cada iteração k (k = 1, ..., 9) um modelo NOVO é treinado e testado no
# Lote k+1, que nunca participa do treinamento (nem da escala, nem da
# validação cruzada interna do SVM).
#   Estratégia A - Janela Expandida : treina com os Lotes 1, 2, ..., k
#   Estratégia B - Janela Deslizante: treina somente com o Lote k
# Classificadores e configuração iguais aos do Passo 3, para que a única
# diferença em relação à linha de base sejam os dados de treinamento.

################################################################################
# 4.1 FUNÇÃO DE UMA ITERAÇÃO (TREINO + TESTE)

# Treina LDA e SVM RBF com os lotes de treino e avalia no lote de teste.
# Retorna as métricas globais, as métricas por classe, as matrizes de confusão
# e os hiperparâmetros escolhidos para o SVM.
executarIteracao = function(estrategia, lotesTreinamento, loteTeste) {

  indicesTreinamento = dados$LOTE %in% lotesTreinamento
  indicesTeste       = dados$LOTE == loteTeste

  # Classes sem amostras no treino (ex.: Tolueno nos Lotes 3, 4 e 5) são
  # retiradas dos níveis do fator, pois o caret não treina com classes vazias.
  # O modelo não consegue prever essas classes, o que é penalizado no F1 do
  # teste quando elas aparecem no lote seguinte.
  rotulosTreinamento = droplevels(dados$CLASS[indicesTreinamento])
  rotulosTeste       = dados$CLASS[indicesTeste]

  # Escore-Z estimado SOMENTE com os lotes de treino desta iteração
  escala = ajustarEscala(dados[indicesTreinamento, nomesAtributos],
                         dados[indicesTeste, nomesAtributos])

  # Mesma configuração do Passo 3 (paramsLDA e paramsSVM definidos em 3.3)
  set.seed(1)
  lda.modelo = train(escala$treinamento,
                     rotulosTreinamento,
                     trControl = paramsLDA,
                     method = "lda")

  set.seed(1)
  svm.modelo = train(escala$treinamento,
                     rotulosTreinamento,
                     trControl = paramsSVM,
                     tuneLength = 8,
                     method = "svmRadial")

  modelos = list("LDA" = lda.modelo, "SVM RBF" = svm.modelo)

  # Descrição dos lotes de treino para as tabelas (ex.: "1-5" ou "5")
  descricaoTreino = paste(unique(range(lotesTreinamento)), collapse = "-")

  metricas  = data.frame()
  porClasse = data.frame()
  matrizes  = list()

  for (nomeModelo in names(modelos)) {
    predicao = predict(modelos[[nomeModelo]], escala$teste)
    res = avaliar(predicao, rotulosTeste)

    # Tempo de treinamento em segundos (no SVM inclui a validação cruzada)
    tempoTreino = modelos[[nomeModelo]]$times$everything[["elapsed"]]

    metricas = rbind(metricas,
                     data.frame(Estrategia     = estrategia,
                                Classificador  = nomeModelo,
                                LoteTeste      = loteTeste,
                                Acuracia       = res$acuracia,
                                PrecisaoMacro  = res$precisaoMacro,
                                RecallMacro    = res$recallMacro,
                                F1Macro        = res$f1Macro,
                                Kappa          = res$kappa,
                                LotesTreino    = descricaoTreino,
                                AmostrasTreino = sum(indicesTreinamento),
                                TempoTreino    = tempoTreino))

    porClasse = rbind(porClasse,
                      data.frame(Estrategia    = estrategia,
                                 Classificador = nomeModelo,
                                 LoteTeste     = loteTeste,
                                 res$classes))

    matrizes[[paste(estrategia, nomeModelo, loteTeste, sep = "|")]] = res$matriz
  }

  hiperparametros = data.frame(Estrategia = estrategia,
                               LoteTeste  = loteTeste,
                               sigma      = svm.modelo$bestTune$sigma,
                               C          = svm.modelo$bestTune$C,
                               AcuraciaCV = max(svm.modelo$results$Accuracy))

  list(metricas        = metricas,
       porClasse       = porClasse,
       matrizes        = matrizes,
       hiperparametros = hiperparametros)
}

################################################################################
# 4.2 EXECUÇÃO DAS ESTRATÉGIAS A E B

# Lotes de treino na iteração k de cada estratégia
estrategias = list(
  "Janela Expandida"  = function(k) 1:k,   # Lotes 1, 2, ..., k
  "Janela Deslizante" = function(k) k      # somente o Lote k
)

resultado.forward           = data.frame()
resultado.porClasse.forward = data.frame()
resultado.hiperparametros   = data.frame()

# Nas últimas iterações da Janela Expandida o treino tem até ~10 mil amostras:
# a validação cruzada do SVM pode levar alguns minutos
for (estrategia in names(estrategias)) {
  for (k in 1:(numeroLotes - 1)) {

    lotesTreinamento = estrategias[[estrategia]](k)
    loteTeste        = k + 1

    cat(sprintf("%s | iteração %d: treino nos Lotes %s -> teste no Lote %d\n",
                estrategia, k, paste(lotesTreinamento, collapse = ","),
                loteTeste))

    iteracao = executarIteracao(estrategia, lotesTreinamento, loteTeste)

    resultado.forward           = rbind(resultado.forward,
                                        iteracao$metricas)
    resultado.porClasse.forward = rbind(resultado.porClasse.forward,
                                        iteracao$porClasse)
    resultado.hiperparametros   = rbind(resultado.hiperparametros,
                                        iteracao$hiperparametros)
    matrizesConfusao[names(iteracao$matrizes)] = iteracao$matrizes
  }
}

# Resultados por iteração
resultado.forward

# Hiperparâmetros do SVM escolhidos em cada iteração
resultado.hiperparametros

################################################################################
# 4.3 COMPARAÇÃO COM A LINHA DE BASE

# Junta as três estratégias em uma única tabela (colunas da linha de base)
comparacao = rbind(resultado.baseline,
                   resultado.forward[, names(resultado.baseline)])
comparacao$Estrategia = factor(comparacao$Estrategia,
                               levels = c("Linha de Base", names(estrategias)))

# Verificação: a iteração 1 das duas estratégias (treino no Lote 1, teste no
# Lote 2) é o mesmo experimento da linha de base, logo os três valores de cada
# classificador devem ser iguais
comparacao[comparacao$LoteTeste == 2, ]

# Média das métricas nos Lotes 2 a 10 para cada estratégia e classificador
mediaEstrategias = aggregate(cbind(Acuracia, F1Macro) ~ Estrategia + Classificador,
                             data = comparacao, FUN = mean)
mediaEstrategias[, c("Acuracia", "F1Macro")] =
  round(mediaEstrategias[, c("Acuracia", "F1Macro")], 4)
mediaEstrategias

ggplot(comparacao, aes(LoteTeste, Acuracia, color = Estrategia)) +
  geom_line() + geom_point() +
  facet_wrap(~ Classificador) +
  scale_x_continuous(breaks = 2:numeroLotes) +
  ylim(0, 1) +
  ggtitle("Acurácia por lote: Linha de Base x Forward Chaining")

ggplot(comparacao, aes(LoteTeste, F1Macro, color = Estrategia)) +
  geom_line() + geom_point() +
  facet_wrap(~ Classificador) +
  scale_x_continuous(breaks = 2:numeroLotes) +
  ylim(0, 1) +
  ggtitle("F1-Score Macro por lote: Linha de Base x Forward Chaining")

# Exemplo do efeito de uma classe ausente no treino: Janela Deslizante treinada
# só com o Lote 5 (sem Tolueno) e testada no Lote 6 (com Tolueno)
matrizesConfusao[["Janela Deslizante|SVM RBF|6"]]

# Salva os resultados para os gráficos e tabelas do relatório
save(resultado.forward, resultado.porClasse.forward, resultado.hiperparametros,
     matrizesConfusao, comparacao, file = "resultado.forward")

rm(estrategias, estrategia, k, lotesTreinamento, loteTeste, iteracao)

################################################################################
# PASSO 5: AVALIAÇÃO DE MODELOS                                                #
################################################################################
# Os dois classificadores treinados nos Passos 3 e 4 pertencem a famílias
# distintas em todos os critérios do enunciado. Este passo documenta essas
# famílias e consolida todas as métricas em data frames no formato longo
# (uma linha por observação), prontos para gráficos e tabelas.

################################################################################
# 5.1 CLASSIFICADORES E SUAS FAMÍLIAS

# LDA    : modela cada classe como uma Normal multivariada com covariância
#          comum e classifica pela regra de Bayes. Fronteira linear, número
#          fixo de parâmetros (médias, covariância e prioris) e saída em
#          probabilidades a posteriori.
# SVM RBF: aprende diretamente a fronteira de máxima margem em um espaço de
#          kernel gaussiano. Fronteira não linear, complexidade que cresce com
#          o número de vetores de suporte e saída somente com a classe.
classificadores = data.frame(
  Classificador   = c("LDA", "SVM RBF"),
  Fronteira       = c("Linear", "Não linear"),
  Abordagem       = c("Generativo", "Discriminativo"),
  Saida           = c("Probabilística", "Não probabilística"),
  Parametrizacao  = c("Paramétrico", "Não paramétrico"),
  Hiperparametros = c("Nenhum", "C e sigma (validação cruzada interna)"))
classificadores

################################################################################
# 5.2 MÉTRICAS GLOBAIS (UMA LINHA POR ESTRATÉGIA, CLASSIFICADOR E LOTE)

# Acuracia       : proporção de acertos
# PrecisaoMacro  : média da precisão das classes presentes no lote
# RecallMacro    : média do recall das classes presentes (acurácia balanceada)
# F1Macro        : média do F1 das classes presentes
# Kappa          : concordância corrigida pelo acaso (0 = acaso, 1 = perfeita)
# LotesTreino    : lotes usados no treinamento (ex.: "1-5" ou "5")
# AmostrasTreino : número de amostras de treinamento
# TempoTreino    : segundos para treinar o modelo (no SVM inclui a validação
#                  cruzada; na linha de base o mesmo modelo serve a todos os
#                  lotes, então o valor se repete)
ordemEstrategias = c("Linha de Base", "Janela Expandida", "Janela Deslizante")

# Converte estratégia e classificador em fatores (ordem fixa nas tabelas e
# gráficos) e ordena as linhas por estratégia, classificador e lote
organizar = function(tabela) {
  tabela$Estrategia    = factor(tabela$Estrategia, levels = ordemEstrategias)
  tabela$Classificador = factor(tabela$Classificador,
                                levels = classificadores$Classificador)
  tabela = tabela[order(tabela$Estrategia, tabela$Classificador,
                        tabela$LoteTeste), ]
  rownames(tabela) = NULL
  tabela
}

metricas = organizar(rbind(resultado.baseline, resultado.forward))

# Verificação: 9 lotes de teste para cada estratégia e classificador
table(metricas$Estrategia, metricas$Classificador)

metricas

################################################################################
# 5.3 MÉTRICAS POR CLASSE

# Uma linha por estratégia, classificador, lote e classe.
# Suporte = amostras da classe no lote (classes sem amostras ficam com NA)
metricasClasse = organizar(rbind(resultado.porClasse,
                                 resultado.porClasse.forward))
metricasClasse$Classe = factor(metricasClasse$Classe, levels = nomesClasses)

# F1 médio de cada classe, considerando somente os lotes em que ela aparece
f1MedioClasse = aggregate(F1 ~ Estrategia + Classificador + Classe,
                          data = metricasClasse, FUN = mean)
ftable(round(xtabs(F1 ~ Estrategia + Classificador + Classe,
                   data = f1MedioClasse), 3))

################################################################################
# 5.4 MATRIZES DE CONFUSÃO EM FORMATO LONGO

# Uma linha por estratégia, classificador, lote, classe predita e classe real
# (formato usado em mapas de calor). Os nomes da lista matrizesConfusao têm o
# formato "Estrategia|Classificador|Lote".
chaves = strsplit(names(matrizesConfusao), "|", fixed = TRUE)

matrizesLongas = do.call(rbind, lapply(seq_along(matrizesConfusao), function(i) {
  data.frame(Estrategia    = chaves[[i]][1],
             Classificador = chaves[[i]][2],
             LoteTeste     = as.integer(chaves[[i]][3]),
             as.data.frame(matrizesConfusao[[i]], responseName = "Amostras"))
}))
matrizesLongas = organizar(matrizesLongas)

# Verificação: 54 matrizes (3 estratégias x 2 classificadores x 9 lotes) com
# 36 células cada
nrow(matrizesLongas) == 54 * 36

################################################################################
# 5.5 RESUMO POR ESTRATÉGIA E CLASSIFICADOR

# Média, desvio padrão e pior valor nos Lotes 2 a 10
resumir = function(d) {
  data.frame(Estrategia       = d$Estrategia[1],
             Classificador    = d$Classificador[1],
             AcuraciaMedia    = mean(d$Acuracia),
             AcuraciaDP       = sd(d$Acuracia),
             AcuraciaMin      = min(d$Acuracia),
             F1MacroMedio     = mean(d$F1Macro),
             F1MacroDP        = sd(d$F1Macro),
             F1MacroMin       = min(d$F1Macro),
             KappaMedio       = mean(d$Kappa),
             TempoTreinoMedio = mean(d$TempoTreino))
}

resumo = do.call(rbind, lapply(split(metricas, list(metricas$Classificador,
                                                    metricas$Estrategia)),
                               resumir))
rownames(resumo) = NULL

# Exibição com 3 casas decimais
cbind(resumo[, 1:2], round(resumo[, -(1:2)], 3))

################################################################################
# 5.6 COMPARAÇÃO ENTRE OS CLASSIFICADORES (SVM RBF x LDA)

# Diferença de F1 macro em cada estratégia e lote (positiva: SVM RBF melhor)
colunas = c("Estrategia", "LoteTeste", "Acuracia", "F1Macro")
doLDA   = metricas[metricas$Classificador == "LDA", colunas]
doSVM   = metricas[metricas$Classificador == "SVM RBF", colunas]

comparacaoClassificadores = merge(doLDA, doSVM,
                                  by = c("Estrategia", "LoteTeste"),
                                  suffixes = c(".LDA", ".SVM"))
comparacaoClassificadores = comparacaoClassificadores[
  order(comparacaoClassificadores$Estrategia,
        comparacaoClassificadores$LoteTeste), ]
rownames(comparacaoClassificadores) = NULL

diferenca = comparacaoClassificadores$F1Macro.SVM -
            comparacaoClassificadores$F1Macro.LDA
comparacaoClassificadores$DiferencaF1 = diferenca
comparacaoClassificadores$Melhor = ifelse(diferenca > 0, "SVM RBF",
                                          ifelse(diferenca < 0, "LDA", "Empate"))
comparacaoClassificadores

# Número de lotes em que cada classificador teve o maior F1 macro
table(comparacaoClassificadores$Estrategia, comparacaoClassificadores$Melhor)

################################################################################
# 5.7 ARMAZENAMENTO

# Todos os data frames do Passo 5 em um único arquivo, para os gráficos e
# tabelas do relatório (carregar com load("resultado.metricas"))
save(classificadores, metricas, metricasClasse, f1MedioClasse, matrizesLongas,
     resumo, comparacaoClassificadores, resultado.hiperparametros,
     file = "resultado.metricas")

rm(chaves, colunas, doLDA, doSVM, diferenca)
