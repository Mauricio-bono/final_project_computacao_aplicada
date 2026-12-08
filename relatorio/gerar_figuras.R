################################################################################
# Gera as figuras do relatório (relatorio/figuras/*.pdf)
#
# Executar a partir da pasta do projeto (a que contém "Dataset"):
#   Rscript relatorio/gerar_figuras.R
#
# Reaproveita os Passos 1 e 2 do projeto_final.R (leitura dos lotes e PCA
# ajustado no Lote 1) e os resultados salvos em resultado.metricas e
# resultado.forward. Não retreina nenhum modelo.
################################################################################

suppressMessages(library(caret))
library(ggplot2)

if (!file.exists("projeto_final.R") || !file.exists("resultado.metricas")) {
  stop("Execute a partir da pasta do projeto, depois de rodar o projeto_final.R")
}

# Executa o projeto_final.R até o fim da seção 2.2 (antes do rm), mantendo
# os objetos 'dados', 'tabelaClasses' e 'projecao'
codigo = readLines("projeto_final.R", encoding = "UTF-8")
fim    = grep("rm(dadosLote1", codigo, fixed = TRUE)[1] - 1
pdf(NULL)                       # descarta os gráficos exibidos pelo script
eval(parse(text = codigo[1:fim], encoding = "UTF-8"))
dev.off()

load("resultado.metricas")      # metricas, matrizesLongas, ...

pasta = file.path("relatorio", "figuras")
dir.create(pasta, showWarnings = FALSE, recursive = TRUE)
salvar = function(grafico, nome, largura = 7, altura = 4) {
  ggsave(file.path(pasta, nome), grafico, width = largura, height = altura)
  cat("Figura salva:", file.path(pasta, nome), "\n")
}

tema = theme_bw(base_size = 10) + theme(legend.position = "bottom")

################################################################################
# Seção 2: classes por lote
contagem = as.data.frame(tabelaClasses)
salvar(ggplot(contagem, aes(Lote, Freq, fill = Classe)) +
         geom_col(position = "dodge") +
         labs(x = "Lote", y = "Número de amostras", fill = NULL) + tema,
       "classes_por_lote.pdf")

################################################################################
# Seção 6: projeção PCA (ajustada no Lote 1) e densidade de PC1
salvar(ggplot(projecao[projecao$LOTE %in% c(1, 2, 5, 10), ],
              aes(PC1, PC2, color = LOTE)) +
         geom_point(alpha = 0.4, size = 0.6) +
         labs(color = "Lote") + tema,
       "pca_lotes.pdf", altura = 4.5)

salvar(ggplot(projecao, aes(PC1, PC2, color = CLASS)) +
         geom_point(alpha = 0.4, size = 0.4) +
         facet_wrap(~ LOTE, ncol = 5) +
         labs(color = NULL) + tema,
       "pca_classes_por_lote.pdf", altura = 4.5)

salvar(ggplot(projecao, aes(PC1, color = LOTE)) +
         geom_density() +
         labs(y = "Densidade", color = "Lote") + tema,
       "densidade_pc1.pdf", altura = 3.5)

################################################################################
# Seção 9: evolução temporal das métricas
for (metrica in c("Acuracia", "F1Macro")) {
  rotulo = c(Acuracia = "ACC", F1Macro = "F1-macro")[[metrica]]
  salvar(ggplot(metricas, aes(LoteTeste, .data[[metrica]],
                              color = Estrategia, shape = Estrategia)) +
           geom_line() + geom_point() +
           facet_wrap(~ Classificador) +
           scale_x_continuous(breaks = 2:10) +
           coord_cartesian(ylim = c(0, 1)) +
           labs(x = "Lote de teste", y = rotulo, color = NULL, shape = NULL) +
           tema,
         sprintf("%s_por_lote.pdf", tolower(metrica)), altura = 3.5)
}

################################################################################
# Seção 9: matrizes de confusão (SVM RBF, teste no Lote 2 x Lote 10)
selecao = matrizesLongas[matrizesLongas$Classificador == "SVM RBF" &
                           matrizesLongas$LoteTeste %in% c(2, 10), ]
selecao$Painel = factor(paste0(selecao$Estrategia, " - Lote ", selecao$LoteTeste),
                        levels = c("Linha de Base - Lote 2",
                                   "Linha de Base - Lote 10",
                                   "Janela Expandida - Lote 10",
                                   "Janela Deslizante - Lote 10"))
selecao = selecao[!is.na(selecao$Painel), ]

# Proporção em relação ao total de cada classe real (coluna)
totais = aggregate(Amostras ~ Painel + Real, data = selecao, FUN = sum)
names(totais)[3] = "TotalReal"
selecao = merge(selecao, totais)
selecao$Proporcao = ifelse(selecao$TotalReal > 0,
                           selecao$Amostras / selecao$TotalReal, NA)

salvar(ggplot(selecao, aes(Real, Predito, fill = Proporcao)) +
         geom_tile(color = "white") +
         geom_text(aes(label = Amostras), size = 2.4) +
         # guide = "legend": a barra de cor (colourbar) falha no ggplot2 4.0.5
         # instalado nesta máquina
         scale_fill_gradient(low = "white", high = "steelblue",
                             limits = c(0, 1), na.value = "grey90",
                             guide = "legend") +
         facet_wrap(~ Painel, ncol = 2) +
         labs(x = "Classe real", y = "Classe predita",
              fill = "Proporção da classe real") +
         tema + theme(axis.text.x = element_text(angle = 45, hjust = 1)),
       "matrizes_confusao_svm.pdf", altura = 6.5)
