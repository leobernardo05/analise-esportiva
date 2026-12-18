# NBA Analytics — guia de arquitetura e estudos

Este guia acompanha uma pergunta do painel até o cálculo que a responde. Comece com **Atlanta Hawks e pontos (PTS)**. No Projeto 1, descrevemos 75 partidas. No Projeto 2, procuramos jogos parecidos. No Projeto 3, verificamos se o histórico ajuda a estimar a pontuação seguinte. Cada pergunta muda o que uma linha dos dados representa.

## 1. Da requisição ao relatório

Na raiz do repositório, com o ambiente virtual ativo, execute os comandos abaixo.

```powershell
python -m pip install -r requirements.txt
python app.py
```

Abra `http://127.0.0.1:5000/`. As dependências de análise em `requirements-analise.txt` são necessárias para reproduzir os modelos e executar a suíte científica. Os resultados prontos bastam para explorar o site.

### Acompanhe uma requisição

1. Ao importar [app.py](../app.py), Python cria `app = Flask(__name__)`. As funções `carregar_partidas`, `identificar_times` e `carregar_outliers` de [projeto1/dados.py](../projeto1/dados.py) leem a base e os relatórios. `NBA_EQUIPES` associa nomes a IDs em texto. `contexto_escudos` disponibiliza os IDs aos templates.
2. Flask registra as rotas dos blueprints. Abra `/selecao-variaveis?time=Atlanta+Hawks&alvo=PTS&metodo=Pearson&top=5`. Em [projeto3_web.py](../projeto3_web.py), `pagina` lê `request.args`, valida as opções e escolhe o arquivo pelo ID cadastrado. Um alvo inválido recebe HTTP 400.
3. `catalogo` lista as equipes. `carregar`, em [arquivos.py](../selecao_variaveis/arquivos.py), abre `data/processed/selecao/1610612737.json.gz`. `ler` chama `conferir` para verificar a combinação. O SHA-256 de um JSON com chaves ordenadas liga a avaliação ao resultado. Alterar a compressão preserva essa identidade.
4. `combinar` agrega posições conforme os métodos marcados. `render_template` entrega os dados a [selecao.html](../templates/selecao.html). Jinja substitui expressões como `{{ alvo }}`, percorre listas com `for` e escolhe interpretações com `if`. O template herda [base.html](../templates/base.html) e inclui [diagnostico_selecao.html](../templates/diagnostico_selecao.html).
5. O navegador recebe HTML. `static/css/style.css` define a identidade compartilhada. `clustering.css` e `selecao.css` tratam os componentes específicos. O script em `base.html` preserva os filtros nas âncoras locais. `static/js/visualizador-clustering.js` controla a visualização dos gráficos do Projeto 2. No Projeto 3, o navegador abre `details` pelo `summary` e o CSS gira a seta pelo atributo `open`.

| Caminho | Função chamada | Dados utilizados |
|---|---|---|
| `/` | `app.inicio` → `projeto1/rotas.py · pagina_inicial` | Partidas e CSVs de anomalias |
| `/clustering` | `clustering/web.py · pagina_clustering` | `clustering/dados.py · carregar_kmeans` |
| `/clustering/comparar` | `clustering/comparacao.py · pagina_comparativa` | `carregar_dados` |
| `/clustering/equipes` | `clustering/equipes.py · pagina_equipes` | `carregar_equipes` |
| `/selecao-variaveis` | `projeto3_web.py · pagina` | Um arquivo por equipe com 18 alvos |

### O que roda fora da requisição

`explorar.py` produz `dados_tratados.csv` e `qualidade.py` gera `relatorio_qualidade.csv`. Os scripts de outliers e clustering produzem CSVs. O Projeto 3 lê diretamente `data/original/stats_times_regular_final.csv`. Os caminhos compartilhados ficam em `compartilhado/caminhos.py`.

Na configuração de produção, a entrada WSGI é o objeto `app` de `app.py`. O bloco protegido por `if __name__ == "__main__"` inicia o servidor local somente na execução direta. Uma nova instância precisa carregar os dados novamente. Os arquivos de `public/static/` espelham os de `static/` para publicação. O teste de paridade em `tests/test_estrutura.py` detecta divergências. A aplicação consulta os resultados enviados com o código, sem depender de gravação persistente ou treinamento na Vercel.

## 2. Projeto 1 — entender a distribuição

Em [projeto1/estatisticas.py](../projeto1/estatisticas.py), `visao_geral` conta registros e partidas únicas por `Game_ID`. Um jogo pode gerar uma linha por equipe. Use `descritivas` para a tabela e `resumir_distribuicao` para investigar uma variável. Os números abaixo são de Atlanta em PTS.

| Medida | Cálculo e exemplo | Como interpretar e onde ter cuidado |
|---|---|---|
| Média e mediana | Σx/n = 118,25 e percentil 50 = 119 pontos | A mediana resiste melhor a extremos. Médias próximas podem esconder distribuições diferentes. |
| Dispersão | Desvio amostral s = √[Σ(x−x̄)²/(n−1)] = 12,60 pontos | Mede dispersão em torno da média. O quadrado dá peso alto a grandes desvios. |
| Coeficiente de variação | 100s/x̄ = 10,66% | Expressa a dispersão relativa. A função exige média positiva e a razão é instável perto de zero. |
| Quartis e IQR | Q1 = 110,5 e Q3 = 126. IQR = Q3−Q1 = 15,5 | Os 50% centrais ocupam essa faixa. As cercas de Tukey são 87,25 e 149,25. Tanto 86 quanto 150 ficam fora. |
| Assimetria | `calcular_assimetrias` usa `Series.skew()`, o terceiro momento padronizado com correção amostral. Resultado −0,2042 | A cauda esquerda é ligeiramente mais longa. O módulo abaixo de 0,5 recebe a classificação aproximadamente simétrica. Isso não demonstra normalidade. |

Em [graficos.py](../projeto1/graficos.py), `histograma` mostra frequências por intervalo, `boxplot` mostra quartis e extremos e `barras_comparativas` compara médias. Veja `comparar_equipes` para a ordenação. `interpretar` e `detalhar_outliers`, em `projeto1/interpretacao.py`, conectam os números ao texto. A rota também usa `analise_complementar.py · preparar_relatorio`.

### Por que os detectores discordam?

Os arquivos em [metodos_outliers](../metodos_outliers/) são scripts com execução no nível do módulo. As funções indicadas abaixo são as operações usadas nesses scripts. Os exemplos contam linhas dos CSVs `data/processed/outliers_*.csv` em toda a base. Um alerta univariado pode repetir uma partida para variáveis diferentes.

| Script e operação | Objetivo e regra | Resultado real e limitação |
|---|---|---|
| `iqr.py` · `quantile` | Procurar extremos por variável fora de [Q1−1,5 IQR, Q3+1,5 IQR] | 198 registros. Uma cauda longa pode gerar muitos alertas legítimos. |
| `zscore.py` · `mean`, `std` | Medir distância à média em desvios amostrais, com abs(z) > 3 para z = (x−x̄)/s | 40 registros. Extremos também podem inflar s e mascarar desvios. |
| `grubbs.py` · `t.ppf` | Testar o extremo de maior desvio com G = max(abs(x−x̄))/s e valor crítico bilateral a 5% | 17 registros. A interpretação pressupõe normalidade aproximada e pode perder força com múltiplos extremos. |
| `ecod.py` · `ECOD` | Somar evidências de caudas empíricas, usando −log da probabilidade de cauda e contaminação de 5% | 120 registros. A raridade marginal pode ignorar uma combinação incomum de valores comuns. |
| `knn.py` · `KNN` | Detectar isolamento pela distância ao quinto vizinho em dados padronizados, com contaminação de 5% | 120 registros. Trocar a escala ou o número de vizinhos muda o resultado. |
| `lof.py` · `LocalOutlierFactor.fit_predict` | Comparar densidade local com a dos vizinhos, até 20. Razões altas indicam isolamento local | 120 registros com contaminação de 5%. A escolha da vizinhança altera a densidade estimada. |
| `dbscan.py` · `DBSCAN.fit_predict` | Identificar ruído fora de regiões densas, com ε = 2,7 e mínimo de 5 amostras | 68 registros. Uma única distância pode não representar todas as densidades. |

Os três totais de 120 decorrem de cortes semelhantes. Compare os IDs antes de afirmar que os detectores marcaram os mesmos jogos. Uma partida excepcional merece investigação antes de qualquer exclusão.

## 3. Projeto 2 — procurar perfis semelhantes

Em [processar_kmeans.py](../clustering/processar_kmeans.py), `main` separa as partidas por equipe. Cada linha contém pontos, rebotes, assistências, roubos, bloqueios, faltas e cestas de três. `StandardScaler` calcula z = (x−μ)/σ para que a escala dos pontos não domine as distâncias. Os perfis salvos permitem voltar às unidades esportivas.

Em [processar_modelos.py](../clustering/processar_modelos.py), `executar_modelo` ajusta os quatro métodos alternativos e `avaliar` verifica se há grupos suficientes para a silhouette. Compare os 75 jogos de Atlanta com K = 3 quando aplicável.

| Método e implementação | Como separa os jogos | Leitura do exemplo |
|---|---|---|
| K-Means · `processar_kmeans.main` | Alterna associação ao centro mais próximo e atualização das médias para minimizar Σ‖xᵢ−μgrupo‖². Usa k-means++ e dez inicializações. | Inércia 367,88 e silhouette 0,1417. Os grupos se sobrepõem. A inércia cai com K e sozinha favorece grupos demais. |
| Hierárquico · `executar_modelo("Hierárquico", k, X)` | Ward une a cada passo os grupos com menor aumento na soma de quadrados interna até restarem K. | Silhouette 0,0967. As primeiras fusões são irreversíveis e podem reunir jogos pouco parecidos. |
| DBSCAN · `executar_modelo("DBSCAN", k, X)` | Expande regiões conectadas com pelo menos cinco amostras na vizinhança de raio 2,7. Dispensa K. | Um grupo e três ruídos entre 75 partidas. Sem dois grupos válidos, a silhouette é indefinida. O raio fixo pode unir grupos. |
| GMM · `executar_modelo("GMM", k, X)` | Ajusta uma mistura Σπₖ N(x; μₖ, Σₖ) por máxima verossimilhança e atribui o componente mais provável. | Silhouette 0,0959. A atribuição final oculta a incerteza entre componentes e há muitos parâmetros para poucas partidas. |
| Espectral · `executar_modelo("Espectral", k, X)` | Constrói um grafo com até dez vizinhos, usa autovetores do laplaciano e agrupa a representação por K-Means. | Silhouette 0,1243. Pode captar formatos curvos, mas depende das conexões escolhidas. |

Para cada jogo, a silhouette é (b−a)/max(a,b). O termo a mede a distância média dentro do grupo e b a menor distância média a outro grupo. Valores próximos de zero indicam fronteiras pouco nítidas. Em Atlanta, K-Means com K = 2 alcança 0,1729, acima dos 0,1417 de K = 3. Consulte também os tamanhos e as médias. O grupo 0 de um modelo não equivale automaticamente ao grupo 0 de outro.

**Quando a unidade muda.** Em [processar_equipes.py](../clustering/processar_equipes.py), `main` primeiro calcula as médias de cada equipe. São 30 linhas. `escolher_dbscan` explora raios com mínimo de três amostras. Em `equipes_metricas.csv`, o fallback com ε = 3,25 cobre as 30 equipes em um único grupo. Cobertura completa pode coexistir com pouca capacidade de separar perfis.

Os nove CSVs de `data/processed/clustering/` se dividem entre atribuições, perfis e métricas. Leia `clustering/dados.py` antes de estudar `clustering/interpretacao.py` e os gráficos em `graficos_kmeans.py`, `visualizacoes.py` e `graficos_equipes.py`.

## 4. Projeto 3 — selecionar históricos para a próxima partida

### Construa uma linha sem olhar o futuro

Em [dados.py](../selecao_variaveis/dados.py), `preparar_dados` coordena a preparação. Para Atlanta e PTS, y é a pontuação da partida t. X contém estatísticas independentes no sentido de **preditores**. Elas podem ser correlacionadas entre si.

1. `ordenar_jogos` e `selecionar_equipe` organizam o recorte temporal. Em `historicos`, `shift(1)` precede a média móvel. O valor de `media_TOV` na linha 6 é a soma das perdas de bola dos jogos 1 a 5 dividida por 5. Nenhuma perda do jogo 6 entra nesse cálculo.
2. Dos 75 jogos, os cinco primeiros fornecem histórico. `separar_temporal` reserva 56 exemplos iniciais para treinamento e 14 finais para avaliação. `tratar_ausencias` ajusta medianas no treino. Uma mediana da temporada inteira usaria informação futura.
3. `identificar_inadequadas` exclui identificadores, resultados do jogo atual e históricos constantes ou inteiramente ausentes. As identidades PTS = 2 FGM + FG3M + FTM e REB = OREB + DREB também valem nas médias alinhadas. O código quebra essas redundâncias preservando o histórico do alvo. Restam 17 preditores para Atlanta/PTS.
4. [processar.py](../selecao_variaveis/processar.py) chama `calcular` e `atualizar`. [estabilidade.py](../selecao_variaveis/estabilidade.py) reúne os rankings em `rankings` e repete o ajuste em prefixos do treino. [arquivos.py](../selecao_variaveis/arquivos.py) reúne resultado e avaliação com `empacotar` e substitui o arquivo por equipe com `gravar`.

### Leia cada método pela pergunta que ele responde

Os arquivos abaixo estão em [selecao_variaveis/metodos](../selecao_variaveis/metodos/). Os exemplos usam Atlanta/PTS, salvo indicação explícita.

#### Pearson — a relação é linear?

`pearson.py · pearson` chama `comum.py · correlacoes`. A correlação r = Σ(dx·dy)/√(Σdx²·Σdy²) usa desvios em relação às médias. Ordenamos pelo módulo para tratar relações positivas e negativas com a mesma força. TOV lidera com r = 0,2460. O sinal é positivo e a magnitude é fraca. O p ajustado de 0,6297 não sustenta rejeitar correlação nula a 5%. Extremos influenciam r e relações curvas podem passar despercebidas.

#### Spearman — a ordem das observações acompanha o alvo?

`spearman.py · spearman` usa a mesma função de correlações, agora com ρ = corr(postos de X, postos de y). Empates recebem o posto médio. TOV também lidera, com ρ = 0,2986 e p ajustado de 0,2226. A associação monotônica continua fraca. Uma curva crescente que se estabiliza pode preservar a ordem. Uma curva em U pode perder essa relação.

#### Significância — quanta evidência há contra a hipótese nula?

`significancia.py · significancia` oferece duas leituras. Em `_individuais`, t = r√((n−2)/(1−r²)) testa cada associação isoladamente. Para **REB**, o histórico de AST lidera com r = −0,4103 e p ajustado de 0,0287. O sinal indica relação inversa na amostra.

Em `_condicionais`, t = βⱼ/EP(βⱼ) testa se o coeficiente é zero com os outros preditores do modelo. Para **OREB**, AST tem β = −1,5603 e p ajustado de 0,0200. Mantidos os demais históricos, mais uma assistência na média recente corresponde a cerca de 1,56 rebote ofensivo a menos na estimativa. Não há inferência causal.

`comum.py · ordenar` aplica Benjamini–Hochberg por família. Para m testes ordenados, qᵢ = min(1, minⱼ≥ᵢ m·pⱼ/j). Menor q vem primeiro, com desempate pelo p bruto e nome. O nível de 5% é aplicado ao q. As médias móveis sobrepostas e a triagem prévia limitam a inferência. Ficar em primeiro lugar pode coexistir com q alto.

#### VIF — quais históricos repetem informação?

`vif.py · vif` e `fatores` examinam a relação de cada X com os demais. VIFⱼ = 1/(1−Rⱼ²) mede a inflação da variância estimada do coeficiente. PF tem o menor VIF, 2,6207. O maior é 525,1113, um alerta de forte redundância. O diagnóstico ordena do menor para o maior e fica fora do consenso.

`reducao.py · reduzir` examina dependência exata, correlações absolutas de pelo menos 0,95 e VIF acima de 10 para a regressão condicional. Consulte os motivos em “Multicolinearidade e variáveis removidas”. Um VIF baixo não assegura que o histórico explique o alvo.

#### Informação mútua — existe dependência além de uma reta?

`informacao_mutua.py · informacao_mutua` estima I(X;Y) = E[ln(p(X,Y)/(p(X)p(Y)))] com três vizinhos. FGA lidera com 0,1992 nats. Valores maiores indicam mais dependência estimada e podem capturar mudanças de direção. A métrica não informa se o alvo sobe ou desce. Poucos exemplos e empates afetam a estimativa. Zero estimado não prova independência.

#### Random Forest — quais históricos ajudam as árvores a dividir o treino?

`random_forest.py · random_forest` ajusta 200 árvores com profundidade máxima 3 e pelo menos quatro exemplos por folha. Cada divisão reduz o erro quadrático do nó em relação à média ponderada dos filhos. A importância agrega as reduções ponderadas ao longo das árvores e normaliza o total. FGA lidera com 0,1575, cerca de 15,75% da importância. Isso não é probabilidade de acerto. Preditores correlacionados podem repartir o crédito.

#### LASSO — o que permanece após penalizar os coeficientes?

`lasso.py · lasso` e `_ajustar` minimizam ‖y−b−Zβ‖²/(2n) + αΣ|βⱼ|. Z usa os desvios padrão do treino de cada divisão. `base_ml.py · divisoes` e `janela` criam blocos temporais crescentes. Entre penalizações que convergiram, vence o menor erro quadrático médio de validação. Empates favorecem α maior.

Para PTS, α = 100 zera todos os coeficientes e sobra o intercepto. Para **BLK**, FGA permanece com β = −0,0358 bloqueio por desvio padrão do histórico. Variáveis correlacionadas podem trocar de posição. A escala de y também importa. [auditar_lasso.py](../selecao_variaveis/auditar_lasso.py) compara as grades em `comparar`. Consulte [os resultados da auditoria](projeto3-resultados.md) antes de interpretar uma lista vazia.

### Refaça o ranking híbrido à mão

Em [hibrido.py](../selecao_variaveis/hibrido.py), `normalizar` converte a posição r de uma lista de N candidatos em (N+1−r)/N. Empates exatos recebem a posição média. `combinar` calcula a média entre listas ativas. Ausência em lista ativa vale zero. Listas vazias ficam fora do denominador. Com menos de duas listas ativas, o painel explica por que não há consenso.

Em Atlanta/PTS, TOV ocupa as posições 1, 1, 3 e 2 em Pearson, Spearman, informação mútua e floresta. O LASSO está vazio. São quatro listas com 17 posições. A nota é (17+17+15+16)/(4×17) = **0,9559**. FGA obtém 0,9265 e FT_PCT, 0,8235. No Top 3, FGA tem quatro votos e três aparições entre os três primeiros. Mudar o Top altera a recorrência exibida, mantendo o cálculo sobre as listas completas. Correlações semelhantes podem duplicar evidência.

### Separe estabilidade de desempenho

`estabilidade.py · estabilidade` compara o Top 3 em treinos de 20, 32 e 44 partidas para Atlanta. `_resumo` calcula a média de J(A,B) = |A∩B|/|A∪B| entre listas não vazias. Para Pearson, 0,1667 indica baixa sobreposição pelo corte de 0,50. Jaccard compara conjuntos e ignora a ordem interna. Uma lista vazia não fornece uma comparação válida.

[avaliar.py](../selecao_variaveis/avaliar.py) usa `avaliar` para ajustar mínimos quadrados com intercepto sobre o Top 3 híbrido padrão. A seleção e os coeficientes ficam fixos. A média móvel usa os cinco jogos anteriores ao jogo previsto. Após cada partida concluída, seu resultado pode entrar na janela seguinte. Mudar as caixas do híbrido na tela não repete a avaliação.

Em `metricas`, e é o valor observado menos a previsão. Nos 14 jogos finais de Atlanta/PTS, os resultados foram os seguintes.

| Medida | Regressão | Média móvel | Leitura |
|---|---:|---:|---|
| MAE = média de abs(e) | 12,5227 | 12,1571 | A média móvel errou menos em pontos absolutos. |
| RMSE = √média(e²) | 14,0963 | 15,4310 | A regressão teve vantagem quando grandes desvios receberam mais peso. |
| R² = 1−Σe²/Σ(y−ȳ)² | −0,1616 | −0,3920 | Ambos tiveram erro quadrático maior que o de usar a média retrospectiva do bloco. |

A média retrospectiva usada em R² só é conhecida depois do teste. Com alvo constante, o denominador zera e o painel mostra um traço. Uma divisão curta não valida outra temporada. Usar esses mesmos 14 jogos para escolher novos parâmetros comprometeria uma avaliação independente.

## 5. Roteiro progressivo de aprendizagem

| Ordem | Leitura | Exercício local e conferência |
|---|---|---|
| 1 | `app.py`, `templates/base.html` | Execute `python -m flask --app app routes`. Localize as cinco páginas e a rota de estáticos. |
| 2 | `projeto1/dados.py`, `estatisticas.py`, `rotas.py` dentro de `projeto1/` | Selecione Atlanta/PTS, refaça as duas cercas de Tukey e localize os extremos no boxplot. |
| 3 | `metodos_outliers/iqr.py`, `zscore.py` e `lof.py` na mesma pasta | Compare os arquivos de saída por ID de jogo e equipe. Explique por que um ponto pode ser raro localmente e comum na temporada. |
| 4 | `clustering/processar_kmeans.py`, `processar_modelos.py`, `processar_equipes.py` | Compare K = 2 e 3 em Atlanta. Explique a queda de inércia e de silhouette. Depois troque para perfis das equipes e identifique o que cada linha representa. |
| 5 | `selecao_variaveis/dados.py` e `tests/test_selecao_variaveis.py` | Ache o deslocamento de um jogo. Explique por que usar PTS do jogo atual em X seria vazamento e usar sua média anterior é válido. |
| 6 | `selecao_variaveis/metodos/`, `estabilidade.py` e `hibrido.py` | Compare Pearson, floresta e LASSO em PTS e BLK. Refaça a nota de TOV, desmarque Spearman e confira a mudança. |
| 7 | `selecao_variaveis/avaliar.py` e `tests/test_revisao_cientifica.py` | Compare Boston/REB com Chicago/AST. A regressão reduz os dois erros no primeiro caso e aumenta ambos no segundo. |

### Inspeção sem reprocessar arquivos

Na raiz do projeto, abra `python` e execute o exemplo abaixo.

```python
from selecao_variaveis.arquivos import PASTA, carregar, conferir
from selecao_variaveis.hibrido import combinar

time = "Atlanta Hawks"
itens = carregar(PASTA / "1610612737.json.gz", time)
resultado, teste = conferir(itens["PTS"], time, "PTS")
print(len(itens), resultado["treino"], teste["n"])  # 18 56 14
metodos = ("Pearson", "Spearman", "Informação mútua", "Random Forest", "LASSO")
h = combinar(resultado["metodos"], metodos)
print(h["ativos"], h["vazios"])
for linha in h["linhas"][:3]:
    print(linha["var"], round(linha["nota"], 4), linha["posicoes"])
print(teste["modelo"], teste["referencia"])
```

Para verificar o sistema completo com as dependências de análise instaladas, execute `python -m unittest discover -s tests`. Para estudar a regeneração, leia [metodologia e reprodução](projeto3-metodologia.md) e a seção 8 do [README](../README.md). Os comandos de processamento gravam arquivos. A inspeção acima apenas lê o lote existente.
