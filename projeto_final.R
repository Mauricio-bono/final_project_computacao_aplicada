################################################################################
# Projeto Final
#
# Passo 1: Carga e Estruturação dos Lotes
#
# Dataset  : Dataset/batch1.dat ... Dataset/batch10.dat
################################################################################

# Remoção de qualquer variável do ambiente
rm(list=ls())

# Garantindo repetibilidade
set.seed(1)

################################################################################
# 1. LEITURA DOS DADOS                                                         #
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
    pares  = linha[-1]
    indice = as.integer(sub(":.*", "", pares))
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

# Data frame único com todas as amostrasS
dados = do.call(rbind, lotes)
rownames(dados) = NULL

# A lista não será mais usada: para obter um lote use dados[dados$LOTE == k, ]
rm(lotes)

################################################################################
# 2. VERIFICAÇÃO DA ESTRUTURA                                                  #
################################################################################

# Dimensões (esperado: 13910 amostras e 130 colunas)
dim(dados)

# Estrutura das primeiras colunas
str(dados[, 1:10])

# Valores ausentes
cat("Valores ausentes no dataset:", sum(is.na(dados)), "\n")

# Total de amostras por lote
table(dados$LOTE)

# Total de amostras por classe em cada lote
table(Lote = dados$LOTE, Classe = dados$CLASS)

################################################################################
# 3. SALVAR OS DADOS ESTRUTURADOS                                              #
################################################################################

# Os dados são salvos SEM normalização ou remoção de outliers: esses
# procedimentos devem ser ajustados somente no treino de cada iteração
save(dados, nomesAtributos, nomesClasses, file = "gas.dados")