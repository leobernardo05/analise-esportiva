# Projeto 3 — auditoria e protocolo temporal

O Flask consulta arquivos locais e importa apenas o agregador leve do pacote na rota do Projeto 3.
Nenhuma leitura ocorre na importação do pacote.

## Arquitetura e riscos

- Projeto 1. app.py carrega as tabelas na inicialização. projeto1/ separa
  leitura, estatísticas, interpretação, visualizações e composição da página.
  analise_complementar.py mantém o relatório complementar. Evitar mutações
  nas tabelas compartilhadas e agregações da temporada na previsão temporal.
- Projeto 2. clustering/processar_*.py prepara artefatos offline. As rotas
  consultam clustering/dados.py e preservam os esquemas dos arquivos.
  A leitura por requisição e a geração de figuras ainda têm custo na Vercel.
  Os projetos web usam compartilhado/graficos.py para serializar PNG.
- As cinco páginas estendem base.html. compartilhado/seletor_equipe.html e os parciais de
  perfis, médias e visualização já permitem reúso. clustering.html e
  comparacao.html compartilham clustering/evidencias.html. style.css é global,
  clustering.css é específico. Há JavaScript embutido na base e no seletor,
  além de visualizador-clustering.js. Para o futuro, usar blueprint próprio,
  bloco extra_css, estilos delimitados e JS separado para evitar colisões.
- tests/test_clustering.py cobre respostas das quatro rotas, contagens de
  gráficos, referências e DBSCAN. Não verifica interação real no navegador
  nem todos os cálculos do Projeto 1. O boxplot em app.py usa vert, parâmetro
  em descontinuação no Matplotlib. Tratar em manutenção separada.

## Fonte e dicionário

data/original/stats_times_regular_final.csv contém 2.238 linhas de 30 equipes
em 1.119 jogos com duas linhas por jogo, de 21/10/2025 a 29/03/2026.
Há 74 a 76 jogos por equipe, sem nulos nem datas repetidas por equipe.
Tipos inferidos pelo pandas antes da conversão de GAME_DATE.

| Colunas | Tipo | Significado e uso |
| --- | --- | --- |
| Team_ID, Game_ID | int64 | Chaves de equipe e jogo |
| TEAM_NAME, MATCHUP, GAME_DATE | texto | Filtro de equipe, confronto e data para ordenação |
| WL, W, L | int64 | Vitória binária, vitórias e derrotas acumuladas. Só WL entra como média passada |
| W_PCT | float64 | Fração acumulada de vitórias |
| MIN | int64 | Minutos da equipe, 240, 265 ou 290. Excluídos |
| FGM, FGA, FG3M, FG3A, FTM, FTA | int64 | Conversões e tentativas de quadra, de três e livres |
| FG_PCT, FG3_PCT, FT_PCT | float64 | Frações de acerto respectivas |
| OREB, DREB, REB | int64 | Rebotes ofensivos, defensivos e totais |
| AST, STL, BLK, TOV, PF, PTS | int64 | Assistências, roubos, tocos, perdas, faltas pessoais e pontos |

As últimas quatro linhas definem 18 alvos quantitativos e fontes históricas.
WL como alvo exigiria protocolo de classificação. Mando e adversário ficam
para uma etapa com calendário pré-jogo validado.

Conferência linha a linha encontrou zero divergências em
PTS = 2 FGM + FG3M + FTM e REB = OREB + DREB. As médias na mesma janela
completa preservam essas identidades. Por convenção, retirar a média do total,
exceto quando for o alvo, caso em que se retira FGM ou OREB, respectivamente.
A regra evita redundância conhecida e preserva o histórico do alvo. Com
ausências, continua conservadora. Outras dependências ainda requerem diagnóstico.

FG_PCT = FGM/FGA, FG3_PCT = FG3M/FG3A, FT_PCT = FTM/FTA e W_PCT = W/(W+L)
até arredondamento de 0,0005. Média de percentuais dá peso igual aos jogos e
difere da razão das somas. W coincide com a soma de WL até o jogo inclusive,
e W+L com a contagem de jogos até essa data. Excluir os acumulados brutos.

## Uso e avaliação

~~~python
import pandas as pd
from selecao_variaveis.dados import preparar_dados

dados = pd.read_csv("data/original/stats_times_regular_final.csv")
amostras = preparar_dados(dados, "Atlanta Hawks", "PTS")
~~~

1. Fornecer uma temporada. Ordenar por data e rejeitar chaves ausentes,
   jogos duplicados e datas ambíguas por equipe. Em cada série aplicar
   shift(1) antes da média de cinco partidas. Descartar o aquecimento.
2. Remover rótulos ausentes sem apagar partidas do histórico. Uma janela
   incompleta produz ausência na respectiva coluna. Dividir os exemplos
   rotulados em 80% iniciais (arredondados para baixo) e restante final.
   Mínimos de 20 e 5 são salvaguardas configuráveis, sem garantia de poder
   estatístico. Fixar o corte antes de comparar métodos no mesmo alvo.
3. Identificar colunas vazias ou constantes e calcular medianas somente
   no treino. Congelar colunas e medianas na avaliação. Atributos históricos
   são causais. A imputação é ajustada no bloco de treino inteiro, portanto
   refazer a preparação em cada dobra temporal interna, sem reutilizar
   medianas de dobras posteriores.
4. Prever um jogo por vez. Resultados já observados durante a avaliação
   alimentam as próximas janelas. Para prever vários jogos de uma só vez
   seria necessário congelar o histórico na origem da previsão.
5. Reservar a avaliação final. No treino, usar validação com janela expansiva,
   considerar dependência serial das janelas sobrepostas e corrigir testes
   múltiplos. Comparar com a média recente do alvo. Verificar estabilidade
   das posições dada a amostra pequena antes de interpretar rankings.

## Etapa 2 — métodos de treinamento

~~~python
from selecao_variaveis.metodos import pearson, spearman, significancia, vif

linear = pearson(amostras)
postos = spearman(amostras)
testes = significancia(amostras, alfa=0.05)
condicionais = [r for r in testes if r.analise == "condicional"]
diagnostico = vif(amostras)
top3 = [r for r in diagnostico if r.posicao_diagnostica is not None][:3]
~~~

Cada função usa somente x_treino e y_treino, com índices iguais, únicos e
crescentes. A equipe vem de Amostras e o alvo do nome da série. Cada lista
contém Resultado, incluindo falhas sem posição e sem p. A entrada habitual
já foi imputada. Se restarem valores não finitos, as correlações usam pares
completos e as regressões usam casos completos na matriz pertinente.

### Associações

Pearson calcula r = Σ(dx dy) / √(Σdx² Σdy²), com desvios das respectivas
médias. Spearman calcula a mesma expressão sobre postos médios nos empates.
Exigem pelo menos três pares e variação nas duas séries. Ordenar por módulo
decrescente, mantendo o sinal em valor_metrica. A classificação descritiva
é fraca abaixo de 0,30, moderada de 0,30 até abaixo de 0,70 e forte a partir
de 0,70. São convenções de leitura. Spearman inclui o r dos mesmos pares.
Diferença positiva em |ρ| − |r| indica maior associação em postos, compatível
com monotonicidade não linear, mas também sensível a extremos e empates.

### Testes e ajuste

Os testes são bilaterais. Para a hipótese de correlação linear populacional
zero, o teste individual usa t = r √((n−2)/(1−r²)), gl = n−2, com limite
infinito na correlação perfeita. O p de pearsonr usa a distribuição exata
sob normalidade bivariada independente, equivalente ao teste t. O p de
spearmanr é assintótico e pode ser impreciso em amostras pequenas.

A família condicional testa cada H0 de coeficiente parcial zero em mínimos
quadrados com intercepto. Centralizar y e padronizar X equivale a ajustar
o intercepto. Para Z = U S Vᵀ, usar B = V S⁻¹, b = B Uᵀ y centralizado.
O erro padrão de b_j é a norma da linha j de B vezes √(SQR/gl), com
SQR igual à soma dos resíduos quadráticos e gl = n−k−1 para k preditores.
O teste usa t = b_j/EP_j. Dividir b_j pelo desvio padrão original de X_j
recupera o coeficiente na unidade original. Suspender a família se gl ≤ 0,
houver constantes, posto incompleto, VIF máximo > 10, estimativas não finitas
ou norma residual ≤ 10⁻¹² da norma do alvo centrado. O corte de VIF é uma
decisão conservadora de estabilidade, não uma condição matemática de existência.

Para m valores-p válidos em ordem crescente, BH calcula para cada i o mínimo
de m p_j/j para j ≥ i, limitado a 1. Ajustar separadamente por equipe, alvo
e família (Pearson individual, Spearman, regressão condicional). O teste
individual reapresenta a família Pearson. Evidência se p ajustado ≤ alfa.
Cada família de significância reinicia posições por p ajustado crescente,
depois p bruto crescente. Em todos os métodos, empates finais usam nome em
ordem alfabética, com posições consecutivas. Para Top 3, 5 ou 10, filtrar a
família e posições válidas antes de limitar a lista.

As janelas sobrepostas podem induzir dependência serial. Os erros padrão
clássicos pressupõem erros independentes e homocedásticos, com normalidade
para inferência t exata. BH não corrige autocorrelação, viés de pré-seleção
no mesmo treino ou todas as formas de dependência entre testes. Com poucas
partidas, tratar os resultados como exploratórios. Um p baixo não estabelece
causalidade nem desempenho futuro. Considerar inferência temporal robusta e
validação em janelas expansivas antes de conclusões preditivas.

### VIF

Para cada coluna padronizada, regredir sobre as demais por mínimos quadrados.
VIF = 1/(1−R²) = soma quadrática centrada / soma quadrática residual.
Excluir constantes e exigir n > k. Tolerância residual relativa quadrática
≤ 10⁻²⁴ indica dependência numérica (VIF infinito). Em matriz singular,
sinalizar o problema e preservar diagnósticos finitos das colunas que não
participam da dependência. Até 5, baixo alerta. Acima de 5, atenção. Acima
de 10, multicolinearidade elevada. Apenas valores finitos recebem
posicao_diagnostica crescente de menor redundância. posicao permanece vazia.
Rever grupos redundantes com conhecimento do domínio antes de excluir colunas.

### Exemplo reproduzível

Com os parâmetros padrão para Atlanta Hawks e PTS, há 56 jogos de treino,
14 reservados e 17 preditores. media_TOV lidera Pearson (0,2460) e Spearman
(0,2986), ambos fracos. Os respectivos p ajustados são 0,6297 e 0,2226.
media_PF tem menor VIF (2,6207). O máximo de 525,1113 em media_FG3M impede
a inferência condicional pelo critério adotado.

## Etapa 3 — seleção offline

Ambiente de análise com scikit-learn 1.9.1. Executar após preparar amostras.

~~~python
from selecao_variaveis.estabilidade import rankings, estabilidade
from selecao_variaveis.metodos import reduzir, vif

resultados = rankings(amostras)
resumo = estabilidade(amostras, top=3)
subconjunto, exclusoes = reduzir(amostras)
diagnostico_final = vif(subconjunto)
~~~

Os resultados trazem parametros como pares chave/valor, conversíveis com
dict(r.parametros). A magnitude é o módulo da métrica. Informação mútua,
impureza e VIF não possuem sinal interpretável. Para obter os primeiros k,
filtrar posições válidas antes de fatiar. A análise é offline e preserva os
14 exemplos finais do caso [Atlanta Hawks e PTS](projeto3-resultados.md).

### Informação mútua e floresta

I(X,Y) = E[ln(p(X,Y)/(p(X)p(Y)))], estimada em nats por vizinhos próximos
(mutual_info_regression, k=3, semente 42, mínimo operacional de 8 exemplos).
Todas as médias são tratadas como contínuas, aproximação especialmente
limitada para WL, com poucos valores possíveis. Empates recebem pequeno
ruído reprodutível pelo estimador. Estimativas negativas são truncadas em
zero. Zero não comprova independência. Poucos jogos, empates e k podem
mudar o ranking. Ordenação decrescente.

RandomForestRegressor usa 200 árvores bootstrap, profundidade máxima 3,
mínimo de 8 exemplos para dividir e 4 por folha, 70% dos atributos por
divisão, erro quadrático, semente 42 e uma tarefa. Mínimo de 12 exemplos.
A importância agrega quedas ponderadas de variância ao dividir nós pelo
atributo, normalizadas por árvore e agregadas na floresta. Ordenar da
maior para a menor. A profundidade e folhas limitam sobreajuste, sem
eliminá-lo. Preditores correlacionados dividem crédito e muitas opções de
corte podem inflar importância. Nenhum desses índices mede causalidade.

### LASSO

Minimizar ||y − b − Zβ||²/(2n) + α Σ|βj| com intercepto livre. Pipeline
StandardScaler e Lasso cíclico. Z usa média e desvio populacional de X
ajustados em cada treino. O alvo mantém a unidade original. Usar 22 valores
logarítmicos de 10⁻⁵ a 10², tolerância 10⁻⁵ e 30 mil iterações. Escolher o
menor erro quadrático médio entre dobras TimeSeriesSplit, favorecendo maior
α em empate. Descartar e registrar candidatos com falha de convergência.
Reajustar no treino completo e suspender se falhar. A grade fixa depende
da escala do alvo. Um ótimo no limite recomenda investigar a grade em nova
validação interna. Ordenar por |β|, preservando sinal e separando zeros
sem posição. Colunas correlacionadas podem substituir umas às outras.

São necessárias pelo menos 20 linhas para duas ou três divisões, com
prefixo inicial de pelo menos 12 e validação de pelo menos 4. Em Atlanta
os treinos internos têm 14, 28 e 42 linhas. Dez candidatos de menor α
não convergiram em todas as dobras. O desempate prefere penalização maior
mesmo quando modelos apenas com intercepto fazem previsões idênticas.

### Redução condicional

rankings ativa significancia(amostras, reduzir_colinearidade=True). A chamada
original continua disponível para examinar a matriz integral. Apenas a família
condicional usa o subconjunto. Remover constantes, depois a cada iteração
priorizar dependências exatas, senão o par de maior |r| se ≥ 0,95, senão
VIF máximo > 10. Proteger media_<alvo> quando há alternativa. Entre candidatos
remover maior VIF, depois maior soma de correlações absolutas, depois nome
lexicograficamente maior. Recalcular após cada remoção. Permanecem os bloqueios
da etapa 2. A seleção no mesmo treino torna a inferência exploratória.

Em Atlanta, PTS combina FGM, FG3M e FTM. Mesmo retirando FGM, FGA e FG_PCT
aproximam suas conversões. O produto das médias difere da média dos produtos
pela covariância na janela e há arredondamento. O mesmo mecanismo envolve
lances livres e bolas de três. A correlação de FTA com FTM foi 0,95415.
O diagnóstico multivariado capta redundância mesmo sem pares tão extremos.

### Estabilidade

Usar até três prefixos expansivos, mínimo inicial de 20, avanço mínimo de
4 jogos e pelo menos duas divisões. Abaixo de 28 linhas registrar inviabilidade.
Refazer filtros e imputação a partir dos históricos brutos de cada prefixo,
inclusive nas subdivisões do LASSO. A frequência é a fração de prefixos
em que a variável aparece no Top k. Registrar todas as posições e comparar
a composição dos conjuntos pelo Jaccard médio |A∩B|/|A∪B| entre pares de
rankings não vazios. Abaixo de 0,5 marcar instabilidade por convenção.
Sem dois rankings válidos o índice fica indefinido. O índice ignora trocas
de ordem dentro do Top k. Os prefixos compartilham jogos e não são réplicas
independentes. A análise descreve persistência, sem medir acurácia futura.

## Etapa 6A — processamento e consulta

A rota `/selecao-variaveis` cobre 30 equipes e 18 alvos quantitativos.
Os 30 arquivos consolidados ocupam 2.961.190 bytes no lote migrado. WL entra apenas como
histórico de vitórias. Para reproduzir o lote no ambiente de análise, execute

~~~powershell
python -m selecao_variaveis.processar --todos --processos 4
python -m selecao_variaveis.avaliar
python -m selecao_variaveis.auditar_lasso
~~~

O primeiro comando produz o lote completo, incluindo a avaliação. Sem
`--todos`, processa os sete alvos iniciais e verifica os demais já presentes.
Cada processo atualiza uma equipe. Apenas combinações ausentes, corrompidas
ou desatualizadas são recalculadas. Se o gzip inteiro estiver ilegível, os
18 alvos são reconstruídos. Uma falha antes da substituição mantém o arquivo
anterior intacto. Repita o comando para retomar. O segundo comando recalcula
as avaliações do lote completo. O terceiro reproduz o estudo do LASSO.

### Formato e integridade

Cada `data/processed/selecao/<Team_ID>.json.gz` contém `Team_ID`, `equipe` e
`alvos`. Para cada alvo, `resultado` conserva as linhas individuais, posições,
parâmetros, versões, corte, exclusões, VIF e estabilidade. O bloco `avaliacao`
inclui o desempenho e os diagnósticos complementares. A aplicação abre
somente a equipe escolhida e calcula o consenso na consulta.

A chave `avaliacao.origem` é SHA-256 do JSON lógico de `resultado`. A chave
`sha256` cobre a avaliação completa, inclusive sua origem. Em ambos os casos
usamos Python `json.dumps` com `sort_keys=True`, `ensure_ascii=False`,
`allow_nan=False`, separadores compactos e UTF-8 sem BOM. A ordem das listas
é preservada. A compressão e a ordem das chaves não afetam a verificação.
A chave opcional `origem_legada` preserva o hash histórico do gzip para
auditoria. O reaproveitamento também verifica a assinatura do CSV, código
de cálculo, avaliação, híbrido e versões. O gerador grava um temporário
no mesmo diretório e faz substituição atômica por equipe.

Na migração de `96986e2`, comparamos integralmente 540 resultados e avaliações
e as 120 configurações híbridas de dois a sete métodos por combinação.
O lote anterior ocupava 3.207.125 bytes em 570 arquivos. O estudo separado
`auditoria_lasso.json.gz` não integra essas contagens.

### Agregação das posições

Para cada lista ativa m de tamanho Nₘ e posição rₘⱼ, a contribuição de j é
(Nₘ + 1 − rₘⱼ) / Nₘ. Uma lista com um único candidato dá 1 a ele.
Usamos a média das posições ocupadas por empates exatos na métrica de ordem,
antes do desempate alfabético. Para significância, empates devem coincidir
em p ajustado e bruto. A tabela mantém as posições individuais originais.
A ausência em uma lista ativa contribui zero. A nota é a soma dividida pelo
número de listas ativas. Métodos vazios e VIF não entram no denominador.
Sem duas listas ativas, o painel informa a limitação e não produz consenso.
Em igualdade de nota, prevalecem maior número de contribuições e código
alfabético. O Top solicitado limita a exibição e define a recorrência,
sem alterar o universo normalizado. Os valores são calculados sem arredondar
e exibidos com quatro casas decimais.

A configuração inicial usa Pearson, Spearman, Informação Mútua, Random Forest
e LASSO. As duas significâncias são opcionais. Correlações entre critérios
podem duplicar evidência. A nota não é probabilidade, efeito causal nem
acurácia. O Jaccard é descritivo e não pesa no consenso. A avaliação final usa a configuração inicial fixa.

### Integridade e avaliação temporal

Em Cleveland/TOV, no prefixo de 33 jogos, Pearson para WL retornou
p = 1,000000000000001. Antes do ajuste BH, valores acima de 1 em até
oito epsilons de máquina são arredondados para 1. As assinaturas anteriores
em `compatibilidade.json` são aceitas apenas para a versão auditada.
O erro impedia a conclusão do cálculo. Na etapa 4C, os 210 arquivos de referência mantiveram seus hashes SHA-256.
Na etapa 6A, o vínculo passou a usar o conteúdo lógico descrito acima.

O Top 3 do consenso padrão de treino alimenta mínimos quadrados com intercepto.
Exigimos posto completo após centralização. Mantemos coeficientes e seleção fixos.
A cada jogo do bloco final de 20%, a referência usa a média dos cinco jogos
precedentes. Ambos os modelos recebem apenas históricos disponíveis antes do jogo.
Os filtros interativos não redefinem esse experimento. O bloco já foi consultado
e não deve orientar ajustes futuros que aleguem validação independente.

Para resíduos e = observado − estimado, MAE = média(|e|), RMSE = √média(e²)
e R² = 1 − Σe²/Σ(y − média do bloco)². Omitimos R² para alvo constante.
Aproveitamentos são proporções, com 0,01 equivalente a um ponto percentual.
Os alertas exploratórios usam o treino, com cercas de Tukey de 1,5 vezes
o intervalo interquartil, assimetria absoluta ≥ 1 e até três valores distintos.
Esses alertas não removem observações.
