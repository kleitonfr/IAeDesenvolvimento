# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # A IA melhora os resultados, mas desenvolve quem programa?
#
# **Análise exploratória de dados (Etapa 3)** · Projeto final – Analista de Dados (EBAC/Semantix) · Kleiton Ferreira
#
# Este notebook responde, com dados, à pergunta de pesquisa: **o uso da IA melhora os resultados, mas desenvolve o profissional e a forma como ele se percebe?** Ela foi desdobrada em sete hipóteses:
#
# - **H1:** quem usa IA também para aprender relata menos perda de confiança na própria capacidade de resolver problemas do que quem a usa apenas para gerar código;
# - **H2:** quanto mais anos de experiência, menor a confiança na precisão das respostas da IA;
# - **H3:** quem está aprendendo a programar percebe a IA como ameaça à carreira com mais frequência do que os profissionais;
# - **H4:** de 2023 a 2025, o uso de IA cresceu enquanto a confiança nela diminuiu;
# - **H5:** os respondentes brasileiros seguem o mesmo padrão observado na amostra global;
# - **H6:** a confiança na IA e a percepção de ameaça à carreira variam conforme o salário;
# - **H7:** quem está menos satisfeito no trabalho usa IA com mais intensidade.
#
# **Fontes.** Stack Overflow Developer Survey de 2023 a 2025 (microdados, uma linha por respondente) e Google Trends (interesse de busca por "ChatGPT" no Brasil). Os dois já passaram pela limpeza (`LimpezaDadosStackOverflow.py` e `LimpezaDadosGoogleTrends.py`) e estão em `dados_tratados/`.
#
# **Como o notebook está organizado.** Ele segue as cinco etapas da análise exploratória da metodologia (seção 5.3 da dissertação):
#
# 1. **Etapa a:** análise descritiva das variáveis;
# 2. **Etapa b:** ajuste dos tipos de variáveis;
# 3. **Etapa c:** detecção e tratamento de dados ausentes;
# 4. **Etapa d:** identificação e tratamento de valores atípicos (outliers);
# 5. **Etapa e:** análise de correlação entre variáveis.
#
# Entre as etapas d e e ficam as hipóteses, uma seção para cada, e o contexto do Google Trends. No fim estão o resumo dos achados, o registro de todas as decisões tomadas e o roteiro do painel no Looker Studio.
#
# **Ferramentas.** Python (pandas) prepara as colunas, SQL (DuckDB) faz as contas das hipóteses e as tabelas finais vão para o Google Planilhas, de onde o Looker Studio lê. As regras que geram cada coluna nova ficam em `FuncoesAnalise.py`, com testes em `tests/`, para que um erro nelas não chegue aos resultados.
#
# Este notebook é gerado a partir de `AnaliseExploratoria.py`, que tem o mesmo conteúdo em formato de script.

# %% [markdown]
# ## 0. Preparação
#
# O parquet do Stack Overflow é carregado em `df`, que fica intacto. Para as contas que ignoram ausentes, usamos uma cópia, `df_analise`, em que `'Não informado'` vira `NaN`. As duas versões são mantidas porque às vezes é preciso distinguir os dois tipos de ausente: a pergunta que não existia naquele ano (`NaN`) e a pergunta que existia, mas ficou sem resposta (`'Não informado'`).

# %%
# 1 - Bibliotecas e configurações
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from FuncoesAnalise import (NAO_INFORMADO, ESCALA_INTENSIDADE, ORDEM_INTENSIDADE, ORDEM_EXPERIENCIA, ORDEM_SATISFACAO,
                            converter_anos_codigo, aplicar_coerencia_idade, limitar_anos_codigo, converter_satisfacao,
                            codificar_confianca, codificar_sentimento, classificar_uso_ia, classificar_intensidade_uso,
                            marcar_categorias, classificar_faixa_experiencia, classificar_perfil,
                            classificar_faixa_satisfacao, marcar_opcoes, classificar_forma_uso, filtrar_salario,
                            classificar_faixa_salarial, testar_associacao, testar_spearman, calcular_percentual,
                            resumir_trends_anual, exportar_tabela, classificar_forca)

pd.set_option('display.max_rows', 60)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', 80)

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 100


def salvar_grafico(fig, nome):
    """ Salva o gráfico em graficos/<nome>.png, para usar no relatório de insights. """
    Path('graficos').mkdir(exist_ok=True)
    fig.savefig(f'graficos/{nome}.png', dpi=150, bbox_inches='tight')


# %%
# 2 - Leitura dos dados tratados
df = pd.read_parquet('dados_tratados/so_enxuta_2023-2025_limpo.parquet')
df_analise = df.replace(NAO_INFORMADO, np.nan)

df_gt = pd.read_parquet('dados_tratados/googleTrends_buscaPorChatGPT_limpo.parquet')
df_gt_estados = pd.read_parquet('dados_tratados/googleTrends_buscaPorRegiao_limpo.parquet')

print('Stack Overflow:', df.shape)
print('Google Trends semanal:', df_gt.shape, '| por estado:', df_gt_estados.shape)

# %%
# 3 - Separação das colunas por tipo
# Multi-resposta são colunas de texto em que algum valor tem ';' (várias opções marcadas na mesma célula)
numericas = df.select_dtypes(include='number').columns.tolist()
texto = df.select_dtypes(exclude='number').columns.tolist()
multi = [coluna for coluna in texto if df[coluna].dropna().astype(str).str.contains(';', regex=False).any()]
texto_simples = [coluna for coluna in texto if coluna not in multi]

print('Numéricas (%d):' % len(numericas), numericas)
print('Multi-resposta com ";" (%d):' % len(multi), multi)
print('Texto simples (%d):' % len(texto_simples), texto_simples)

# %% [markdown]
# ## Etapa a: análise descritiva das variáveis
#
# O primeiro passo é conhecer o tamanho e a estrutura dos dados: quantas linhas há por ano, de que tipo é cada coluna e onde estão os ausentes.

# %%
# 1 - Tamanho e tipos
print('Linhas:', len(df), '| colunas:', df.shape[1])
print()
df.info()

# %%
# 2 - Linhas por ano, no total e no Brasil
respondentes = (pd.concat([df.assign(recorte='Global'), df[df['Country'] == 'Brazil'].assign(recorte='Brasil')])
                .groupby(['SurveyYear', 'recorte']).size().reset_index(name='n_respondentes'))
respondentes['ano'] = respondentes['SurveyYear'].astype(int)
respondentes = respondentes[['ano', 'recorte', 'n_respondentes']]
display(respondentes.pivot(index='ano', columns='recorte', values='n_respondentes'))
exportar_tabela(respondentes, 'geral_respondentes_por_ano')

# %%
# 3 - Gráfico do número de respondentes por ano
fig, eixo = plt.subplots(figsize=(7, 4))
globais = respondentes[respondentes['recorte'] == 'Global']
barras = eixo.bar(globais['ano'].astype(str), globais['n_respondentes'], color='#4C72B0')
eixo.bar_label(barras, labels=[f'{n:,}'.replace(',', '.') for n in globais['n_respondentes']])
eixo.set_title('Respondentes do Stack Overflow por ano')
eixo.set_xlabel('Ano da pesquisa')
eixo.set_ylabel('Respondentes')
salvar_grafico(fig, 'aed_respondentes_por_ano')
plt.show()

# %% [markdown]
# A amostra encolhe a cada ano: são 89.184 respostas em 2023, 65.437 em 2024 e 49.191 em 2025, uma queda de 45%. O Brasil acompanha a queda (2.042, 1.375 e 825 respostas) e representa 2,3% de quem informou o país nos três anos. Por isso toda comparação entre anos usa **proporção**, e não contagem, e o `n` de cada grupo aparece ao lado.

# %%
# 4 - Resumo por coluna: tipo, valores distintos e os dois tipos de ausente
# isnull() não enxerga 'Não informado', por isso essa contagem é feita à parte
resumo = pd.DataFrame({
    'tipo': df.dtypes.astype(str),
    'valores_distintos': df.nunique(),
    'NaN': df.isnull().sum(),
    "'Não informado'": (df == NAO_INFORMADO).sum(),
})
display(resumo)

# %% [markdown]
# Das 35 colunas, 33 são texto e 13 guardam várias respostas na mesma célula, separadas por `;`. Os `NaN` aparecem só nas colunas que não existiam em algum dos anos: `JobSat`, `AIThreat` e `AIComplex` começam em 2024, e `AIFrustration` e as tarefas feitas "principalmente" ou "parcialmente" com IA só existem em 2025. Já o `'Não informado'` aparece em quase todas as colunas de texto.


# %%
# 5 - Distribuição das principais variáveis categóricas por ano
def mostrar_proporcao_por_ano(coluna):
    """ Mostra o percentual de cada resposta por ano, sobre quem respondeu, e o n de cada ano na última linha. """
    respondidas = df_analise[['SurveyYear', coluna]].dropna()
    tabela = pd.crosstab(respondidas[coluna], respondidas['SurveyYear'], normalize='columns').mul(100).round(1)
    tabela.loc['n (quem respondeu)'] = respondidas['SurveyYear'].value_counts().sort_index()
    return tabela


for coluna in ['CoderProfile', 'AISelect', 'AITrust', 'AISentiment', 'AIThreat']:
    print(f'--- {coluna} (% por ano, sobre quem respondeu)')
    display(mostrar_proporcao_por_ano(coluna))

# %% [markdown]
# **Leitura.** O perfil da amostra é estável: cerca de 76% são desenvolvedores de profissão nos três anos, e quem está aprendendo a programar fica entre 5% e 6%. Já as perguntas sobre IA mudam bastante:
#
# - **o uso cresce:** 44,4% usavam IA em 2023 e 61,8% em 2024. Em 2025 a pergunta mudou de formato e passou a medir a frequência de uso, mas a soma das três frequências chega a 78,5%, e 47,1% usam IA todos os dias;
# - **a confiança cai em 2025:** quem confia "muito" ou "um pouco" na precisão da IA passa de 42,2% e 43,0% para 32,8%, e quem desconfia muito sobe de 5,5% para 19,6%;
# - **o sentimento favorável também cai:** de 76,3% em 2023 para 59,7% em 2025, enquanto o desfavorável sobe de 3,2% para 20,4%;
# - **a percepção de ameaça ao emprego sobe:** de 12,1% em 2024 para 15,0% em 2025.
#
# Esses números são o ponto de partida das hipóteses, testadas adiante com os grupos de cada uma.

# %%
# 6 - Os 10 países com mais respostas em cada ano (% sobre quem informou o país)
paises = df_analise[['SurveyYear', 'Country']].dropna()
paises_top = (paises.groupby('SurveyYear')['Country'].value_counts(normalize=True).mul(100).round(1)
              .groupby(level=0).head(10).reset_index(name='percentual'))
display(paises_top.pivot(index='Country', columns='SurveyYear', values='percentual').sort_values('2025', ascending=False))

# %% [markdown]
# Os Estados Unidos concentram cerca de 20% das respostas, seguidos de Alemanha (8%), Índia (7%) e Reino Unido (6%). O Brasil fica perto de 2,3% e, em 2025, sai do grupo dos 10 países por pouco. A amostra é dominada por países de renda alta, o que pesa na comparação de salários (H6).

# %% [markdown]
# ## Etapa b: ajuste dos tipos de variáveis
#
# Das 35 colunas, só `ConvertedCompYearly` e `AnnualCompensation` são numéricas. As outras são texto, inclusive algumas que guardam números. As hipóteses precisam de quatro colunas numéricas novas. As originais ficam intactas, e cada conversão gera uma coluna nova em `df_h`, a tabela de trabalho das hipóteses.

# %%
# 1 - Tabela de trabalho das hipóteses
df_h = df.copy()
df_h['ano'] = df_h['SurveyYear'].astype(int)
df_h['brasil'] = df_h['Country'] == 'Brazil'

# %% [markdown]
# **`YearsCode` → `anos_codigo`.** Em 2023 e 2024 a resposta era uma lista de 1 a 50 com duas opções em texto: `Less than 1 year` (968 e 569 pessoas) e `More than 50 years` (353 e 254). Em 2025 a pergunta passou a aceitar números de 1 a 100, sem essas opções, e 248 pessoas responderam acima de 50. As decisões:
#
# - `Less than 1 year` vira 0,5, o ponto médio entre 0 e 1;
# - `More than 50 years` vira 51. O 51 é só um rótulo para "mais de 50", o menor inteiro acima de 50: ele mantém a ordem sem inventar um valor real;
# - em 2025, tudo acima de 50 também vira 51, para os três anos usarem a mesma régua. Esse teto só é aplicado na etapa d, depois da regra de coerência com a idade;
# - o valor exato do 51 não muda os resultados: a H2 usa faixas, e a correlação de Spearman usa a ordem. Por isso esta coluna não tem média.

# %%
# 2 - Como YearsCode aparece em cada ano
anos_originais = converter_anos_codigo(df_h['YearsCode'])
formato_anos = pd.DataFrame({
    'minimo': anos_originais.groupby(df_h['ano']).min(),
    'maximo': anos_originais.groupby(df_h['ano']).max(),
    "'Less than 1 year'": (df_h['YearsCode'] == 'Less than 1 year').groupby(df_h['ano']).sum(),
    "'More than 50 years'": (df_h['YearsCode'] == 'More than 50 years').groupby(df_h['ano']).sum(),
    'numeros acima de 50': ((anos_originais > 50) & (df_h['YearsCode'] != 'More than 50 years')).groupby(df_h['ano']).sum(),
})
display(formato_anos)

# %% [markdown]
# **`JobSat` → `satisfacao`.** A pergunta já pedia uma nota de 0 a 10, guardada como texto. A conversão só lê o texto como número, e `'Não informado'` vira `NaN`. O guia de análise (alerta A1) mantinha `JobSat` como texto porque ela não seria usada em cálculos. A H7 precisa de média, mediana e correlação, e a coluna nova registra essa mudança.
#
# **`AITrust` e `AISentiment` → escalas de 1 a 5.** O critério é a ordem da própria pergunta, do mais negativo ao mais positivo, com o meio valendo 3. `Unsure` fica de fora, porque "não tenho certeza" é falta de opinião, e não um ponto entre favorável e desfavorável. Já `Indifferent` é uma posição, "nem a favor nem contra", e vale 3. Esses números só entram na correlação de Spearman, que usa a ordem e ignora a distância entre os níveis. Os percentuais usam as categorias direto. As tabelas abaixo conferem que cada categoria foi para o número certo.

# %%
# 3 - Satisfação no trabalho e escalas de confiança e sentimento
df_h['satisfacao'] = converter_satisfacao(df_h['JobSat'])
df_h['confianca_ia'] = codificar_confianca(df_h['AITrust'])
df_h['sentimento_ia'] = codificar_sentimento(df_h['AISentiment'])

print('Notas válidas de satisfação por ano:', df_h.groupby('ano')['satisfacao'].count().to_dict())
display(pd.crosstab(df_h['AITrust'], df_h['confianca_ia'].fillna(-1)).rename(columns={-1: 'NaN'}))
display(pd.crosstab(df_h['AISentiment'], df_h['sentimento_ia'].fillna(-1)).rename(columns={-1: 'NaN'}))

# %% [markdown]
# ## Etapa c: detecção e tratamento de dados ausentes
#
# Os ausentes aparecem de duas formas, e cada uma tem um significado:
#
# - **`NaN` (estrutural):** a pergunta não existia naquele ano. Não é falta de resposta, é falta de pergunta;
# - **`'Não informado'`:** a pergunta existia, mas a pessoa não respondeu ou ela não apareceu para essa pessoa.
#
# A tabela abaixo mostra, para cada coluna e ano, o percentual de cada tipo.

# %%
# 1 - Percentual de 'Não informado' e de NaN estrutural por coluna e ano
colunas_pesquisa = [coluna for coluna in df.columns if coluna not in ['SurveyYear', 'ResponseId']]
ausentes = []
for ano, grupo in df.groupby('SurveyYear'):
    for coluna in colunas_pesquisa:
        ausentes.append({
            'coluna': coluna,
            'ano': int(ano),
            'pct_nao_informado': round(100 * (grupo[coluna] == NAO_INFORMADO).mean(), 1),
            'pct_estrutural': round(100 * grupo[coluna].isna().mean(), 1),
        })
ausentes = pd.DataFrame(ausentes)
exportar_tabela(ausentes, 'aed_ausentes')
display(ausentes.pivot(index='coluna', columns='ano', values='pct_nao_informado'))

# %%
# 2 - Mapa de calor do 'Não informado' (em branco: a pergunta não existia naquele ano)
mapa = ausentes.pivot(index='coluna', columns='ano', values='pct_nao_informado')
inexistente = ausentes.pivot(index='coluna', columns='ano', values='pct_estrutural') == 100
fig, eixo = plt.subplots(figsize=(7, 11))
sns.heatmap(mapa.mask(inexistente), annot=True, fmt='.0f', cmap='Reds', cbar_kws={'label': "% de 'Não informado'"}, ax=eixo)
eixo.set_title("Percentual de 'Não informado' por coluna e ano\n(em branco: a pergunta não existia no ano)")
eixo.set_xlabel('Ano da pesquisa')
eixo.set_ylabel('')
eixo.grid(False)
salvar_grafico(fig, 'aed_ausentes')
plt.show()

# %% [markdown]
# **Leitura.** Três pontos pedem cuidado:
#
# - **`AISelect` tem 31,5% de `'Não informado'` em 2025**, contra 1,4% em 2023 e 6,9% em 2024. O mesmo acontece com `Country` (1,4%, 9,9% e 28,0%). Isso pode indicar que muita gente deixou o questionário de 2025 antes dessas perguntas. Como a comparação de uso entre anos (H4) usa só quem respondeu, parte da mudança pode vir de quem ficou na amostra, e não só de mudança de comportamento;
# - **`JobSat` tem 55,5% e 45,8% sem resposta** em 2024 e 2025, e `WorkExp` passa de 50% em 2023 e 2024. Por isso a H2 usa `YearsCode` (anos programando, com 2,0% a 12,5% de ausência), e não a experiência profissional;
# - **nas tarefas feitas com IA em 2025** (`AIWorkflowUseCurrently mostly AI` e `partially AI`), o `'Não informado'` é alto (77,2% e 57,3%) porque a pessoa só marca as tarefas em que usa IA daquela forma. Por isso a H1 considera as duas colunas juntas: tem resposta quem marcou alguma tarefa em pelo menos uma delas.
#
# **Regra adotada para os ausentes.** Os ausentes não são preenchidos. Todo percentual usa como base quem respondeu a pergunta: `'Não informado'` sai da base, e o `n` de cada grupo aparece ao lado. Preencher (com a resposta mais comum, por exemplo) inventaria opiniões, que são justamente o que se quer medir.

# %% [markdown]
# ## Etapa d: identificação e tratamento de valores atípicos
#
# Três colunas têm valores que precisam de critério antes de entrar nas contas: o salário anual em dólar (`ConvertedCompYearly`), o salário em moeda local (`AnnualCompensation`) e os anos programando (`anos_codigo`).

# %%
# 1 - Salário anual em dólar: distribuição por ano
percentis = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
display(df_h.groupby('ano')['ConvertedCompYearly'].describe(percentiles=percentis).round(0))

# %%
# 2 - Quantos salários ficam fora da regra do IQR (Q1 - 1,5*IQR e Q3 + 1,5*IQR)
def contar_fora_iqr(serie):
    """ Conta os valores fora da regra do IQR, que marca como atípico o que está longe do meio da distribuição. """
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((serie < q1 - 1.5 * iqr) | (serie > q3 + 1.5 * iqr)).sum())


iqr_por_ano = df_h.groupby('ano')['ConvertedCompYearly'].agg(validos='count', fora_do_iqr=contar_fora_iqr)
display(iqr_por_ano)

# %% [markdown]
# **Leitura.** O salário em dólar tem extremos claros: o mínimo é US$ 1 nos três anos, o percentil 1 fica entre US$ 65 e US$ 439 por ano, e o máximo chega a US$ 74 milhões (2023). A média (de US$ 86 mil a US$ 103 mil) fica bem acima da mediana (de US$ 65 mil a US$ 75 mil), sinal de assimetria: poucos valores muito altos puxam a média para cima. Por isso as comparações usam faixas e mediana, e não a média.
#
# **Por que não usamos a regra do IQR.** Ela marcaria como atípicos 2.206, 978 e 1.062 salários, todos acima de cerca de US$ 220 mil a US$ 244 mil por ano. Esse valor é comum para desenvolvedores experientes nos Estados Unidos, então a regra cortaria salários reais. Isso acontece porque a distribuição mistura países com níveis de salário muito diferentes.

# %%
# 3 - Histograma em escala logarítmica e boxplot por ano
salarios = df_h[['ano', 'ConvertedCompYearly']].dropna()
salarios = salarios[salarios['ConvertedCompYearly'] > 0]
fig, eixos = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(np.log10(salarios['ConvertedCompYearly']), bins=60, ax=eixos[0], color='#4C72B0')
eixos[0].set_title('Salário anual em dólar (escala log10)')
eixos[0].set_xlabel(r'log10 do salário (3 = US\$ 1 mil; 6 = US\$ 1 milhão)')
eixos[0].set_ylabel('Respondentes')
sns.boxplot(data=salarios, x='ano', y='ConvertedCompYearly', ax=eixos[1], color='#4C72B0', fliersize=1, log_scale=True)
eixos[1].set_title('Salário anual por ano (escala log)')
eixos[1].set_xlabel('Ano da pesquisa')
eixos[1].set_ylabel(r'US\$ por ano')
salvar_grafico(fig, 'aed_salario')
plt.show()

# %% [markdown]
# **Critério adotado.** Ficam os salários entre US$ 1.000 e o percentil 99 de cada ano. Abaixo de US$ 1.000 por ano há valores que parecem salário mensal ou erro de digitação, e acima do percentil 99 aparecem valores de milhões, que distorcem qualquer comparação. O salário original continua em `ConvertedCompYearly`; o filtrado fica em `salario_filtrado`.
#
# **`AnnualCompensation` não é usada.** Ela está na moeda local de cada pessoa (coluna `Currency`), então não é comparável entre países, e tem valores da ordem de 1e150. `ConvertedCompYearly` já é o mesmo salário convertido em dólar.

# %%
# 4 - Aplicação do critério: salários entre US$ 1.000 e o percentil 99 de cada ano
df_h['salario_filtrado'] = filtrar_salario(df_h['ConvertedCompYearly'], df_h['ano'])
efeito_salario = pd.DataFrame({
    'validos_antes': df_h.groupby('ano')['ConvertedCompYearly'].count(),
    'validos_depois': df_h.groupby('ano')['salario_filtrado'].count(),
    'limite_p99': df_h.groupby('ano')['ConvertedCompYearly'].quantile(0.99).round(0),
})
efeito_salario['removidos'] = efeito_salario['validos_antes'] - efeito_salario['validos_depois']
display(efeito_salario)

# %% [markdown]
# Saem 1.137 salários em 2023, 780 em 2024 e 963 em 2025, entre 2,4% e 4,0% dos informados. Os limites do percentil 99 ficam entre US$ 394 mil e US$ 441 mil por ano.

# %% [markdown]
# **Coerência entre anos programando e idade.** Comparamos os anos programando com a idade máxima da faixa etária de cada pessoa: 17 para menores de 18 anos, 24 para a faixa de 18 a 24, e assim por diante até 64. As faixas "65 anos ou mais" e "prefiro não dizer" não têm limite. Quando os anos programando passam da idade máxima, a resposta é impossível. Por exemplo, 13 das 42 pessoas que disseram programar há 100 anos, em 2025, têm entre 18 e 24 anos.
#
# Nesses casos `anos_codigo` vira `NaN`: a pessoa sai da H2 e da correlação, mas continua nas outras hipóteses. A regra usa o valor original, antes do teto de 51. Se o teto viesse antes, alguém de 45 a 54 anos que respondeu 100 viraria 51 e passaria pela regra.

# %%
# 5 - Anos programando: respostas impossíveis pela idade
# A regra usa o valor original, antes do teto de 51 (ver FuncoesAnalise.aplicar_coerencia_idade)
anos_coerentes = aplicar_coerencia_idade(anos_originais, df_h['Age'])
impossivel = anos_originais.notna() & anos_coerentes.isna()
display(pd.crosstab(df_h.loc[impossivel, 'Age'], df_h.loc[impossivel, 'ano'], margins=True, margins_name='Total'))
coerencia = impossivel.groupby(df_h['ano']).sum().reset_index(name='removidos')
exportar_tabela(coerencia, 'aed_coerencia_idade')
print('Respostas impossíveis removidas:', int(impossivel.sum()), 'de', int(anos_originais.notna().sum()), 'válidas',
      f'({100 * impossivel.sum() / anos_originais.notna().sum():.2f}%)')

# %% [markdown]
# São 97 respostas impossíveis (25 em 2023, 18 em 2024 e 54 em 2025), 0,05% das 190.346 válidas. O resultado das hipóteses não muda com a remoção, mas o critério fica registrado. Em 2023 e 2024 a faixa "menos de 18 anos" concentra parte dos casos; em 2025 essa faixa não existia no questionário.

# %%
# 6 - Teto de 51 e distribuição final de anos programando
df_h['anos_codigo'] = limitar_anos_codigo(anos_coerentes)
print('Respostas acima de 51 que passam a valer 51, por ano:', (anos_coerentes > 51).groupby(df_h['ano']).sum().to_dict())
fig, eixo = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df_h, x='ano', y='anos_codigo', ax=eixo, color='#4C72B0', fliersize=1)
eixo.set_title('Anos programando por ano (depois da regra da idade e do teto de 51)')
eixo.set_xlabel('Ano da pesquisa')
eixo.set_ylabel('Anos programando')
salvar_grafico(fig, 'aed_anos_codigo')
plt.show()

# %% [markdown]
# Depois da regra da idade, 178 respostas de 2025 com valores acima de 51 passam a valer 51, como a categoria "mais de 50" dos outros anos.
#
# O gráfico mostra outra mudança: **a amostra de 2025 é mais experiente.** A mediana de anos programando passa de 11 anos (2023 e 2024) para 14 anos em 2025, e quem programa há 20 anos ou mais passa de 26% para 34,5%. Como a experiência pode estar ligada à confiança na IA (H2), parte da queda de confiança em 2025 (H4) pode vir dessa mudança no perfil de quem respondeu. A H2 permite conferir isso, porque compara as faixas de experiência dentro de cada ano.

# %%
# 7 - WorkExp tem o mesmo formato novo em 2025, mas não é usada nas hipóteses
experiencia_trabalho = pd.to_numeric(df_h['WorkExp'], errors='coerce')
print('WorkExp acima de 50 por ano:', (experiencia_trabalho > 50).groupby(df_h['ano']).sum().to_dict())
print("WorkExp com 'Não informado' por ano (%):",
      (df_h['WorkExp'] == NAO_INFORMADO).groupby(df_h['ano']).mean().mul(100).round(1).to_dict())

# %% [markdown]
# `WorkExp` (experiência profissional) tem o mesmo formato novo em 2025, com 147 respostas acima de 50, mas não é usada nas hipóteses: falta em mais da metade das respostas de 2023 e 2024 (51,1% e 54,7%). Fica só o registro.

# %% [markdown]
# ## Montagem das colunas das hipóteses
#
# Com os tipos ajustados e os valores atípicos tratados, criamos as colunas que as hipóteses usam. Quase todas são **indicadores**: valem 1 (sim), 0 (não) ou `NaN` (sem resposta). A média de um indicador é a proporção de "sim", e quem não respondeu fica fora da base sem esforço extra. As regras de cada coluna estão em `FuncoesAnalise.py`, com o motivo de cada uma no próprio código.

# %%
# 1 - Uso e intensidade de uso de IA
eh_2025 = df_h['ano'] == 2025
df_h['usa_ia'] = classificar_uso_ia(df_h['AISelect'])
# A intensidade só existe em 2025: em 2023 e 2024 o 'Yes' não diz a frequência, e só os 'No' virariam "Não usa"
df_h['intensidade_uso'] = classificar_intensidade_uso(df_h['AISelect']).where(eh_2025)
df_h['intensidade_num'] = df_h['intensidade_uso'].map(ESCALA_INTENSIDADE).astype(float)
df_h['uso_diario'] = marcar_categorias(df_h['intensidade_uso'], positivas=['Diária'])

# 2 - Confiança, sentimento e ameaça
df_h['confia_ia'] = marcar_categorias(df_h['AITrust'], positivas=['Highly trust', 'Somewhat trust'])
df_h['sentimento_favoravel'] = marcar_categorias(df_h['AISentiment'], positivas=['Favorable', 'Very favorable'])
df_h['ameaca_ia'] = marcar_categorias(df_h['AIThreat'], positivas=['Yes'])
df_h['ameaca_incerto'] = marcar_categorias(df_h['AIThreat'], positivas=["I'm not sure"])

# 3 - Faixas e perfis
df_h['faixa_experiencia'] = classificar_faixa_experiencia(df_h['anos_codigo'])
df_h['perfil'] = classificar_perfil(df_h['CoderProfile'])
df_h['faixa_salarial'] = classificar_faixa_salarial(df_h['salario_filtrado'], df_h['Country'], df_h['ano'])
df_h['faixa_satisfacao'] = classificar_faixa_satisfacao(df_h['satisfacao'])

# 4 - Tarefas feitas com IA e frustrações (respostas múltiplas, só em 2025)
colunas_tarefas = ['AIWorkflowUseCurrently mostly AI', 'AIWorkflowUseCurrently partially AI']
df_h['usa_ia_aprender'] = marcar_opcoes(df_h, colunas_tarefas, ['Learning new concepts or technologies', 'Learning about a codebase'])
df_h['usa_ia_codigo'] = marcar_opcoes(df_h, colunas_tarefas, ['Writing code'])
df_h['forma_uso'] = classificar_forma_uso(df_h['usa_ia_aprender'], df_h['usa_ia_codigo'])
df_h['perdeu_confianca'] = marcar_opcoes(df_h, ['AIFrustration'], ['less confident in my own problem-solving'])
df_h['frustracao_quase_certa'] = marcar_opcoes(df_h, ['AIFrustration'], ['almost right, but not quite'])
df_h['frustracao_depuracao'] = marcar_opcoes(df_h, ['AIFrustration'], ['Debugging AI-generated code is more time-consuming'])
df_h['frustracao_entender'] = marcar_opcoes(df_h, ['AIFrustration'], ['hard to understand how or why the code works'])

# %%
# 5 - Conferência: quantas pessoas têm cada coluna nova, por ano
colunas_novas = ['anos_codigo', 'satisfacao', 'confianca_ia', 'sentimento_ia', 'usa_ia', 'intensidade_uso', 'uso_diario',
                 'confia_ia', 'sentimento_favoravel', 'ameaca_ia', 'ameaca_incerto', 'faixa_experiencia', 'perfil',
                 'salario_filtrado', 'faixa_salarial', 'faixa_satisfacao', 'usa_ia_aprender', 'usa_ia_codigo',
                 'forma_uso', 'perdeu_confianca']
display(df_h.groupby('ano')[colunas_novas].count().T)

# %% [markdown]
# **Leitura.** As colunas novas têm o tamanho esperado. `usa_ia` tem 87.973, 60.907 e 33.720 respostas, o mesmo `n` da pergunta original sem os `'Não informado'`. As colunas de 2025 (`intensidade_uso`, `forma_uso`, `perdeu_confianca`) só têm valores nesse ano. Na H1, 18.820 pessoas caem num dos dois grupos; as outras 3.384 que marcaram tarefas com IA só a usam para outras tarefas, como documentação ou testes, e ficam de fora. Na H6, a faixa salarial cobre 44.692, 20.147 e 20.973 pessoas, porque os países com menos de 100 salários válidos no ano ficam de fora.

# %%
# 6 - Recortes: Global (todos, inclusive o Brasil) e Brasil
df_recortes = pd.concat([df_h.assign(recorte='Global'), df_h[df_h['brasil']].assign(recorte='Brasil')], ignore_index=True)
print(df_recortes.groupby(['recorte', 'ano']).size())
