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
import textwrap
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
# - **confiança e sentimento parecem cair muito em 2025:** quem confia "muito" ou "um pouco" na precisão da IA passa de 42,2% e 43,0% para 32,8%, e o sentimento favorável de 76,3% para 59,7%. Esses números, porém, misturam públicos diferentes: em 2025 as duas perguntas passaram a ser feitas também a quem não usa IA (etapa c). Entre quem usa IA, a queda é menor e acontece nos dois anos: a confiança vai de 48,2% para 43,0% e 39,3%, e o sentimento favorável de 84,8% para 76,8% e 72,6% (H4);
# - **a percepção de ameaça ao emprego sobe:** de 12,1% em 2024 para 15,0% em 2025 (entre quem usa IA, de 12,1% para 15,2%).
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
# ### Quem recebeu as perguntas sobre IA
#
# Na base limpa, quem não recebeu uma pergunta também aparece como `'Não informado'`. Nas perguntas sobre IA, isso esconde uma mudança no público de cada ano. A tabela mostra, para cada resposta de `AISelect`, a parte que respondeu as perguntas de confiança, sentimento e ameaça.

# %%
# 1 - Parte de cada grupo de uso que respondeu as perguntas sobre IA, por ano (%)
grupo_uso = df_h['AISelect'].where(~df_h['AISelect'].str.startswith('Yes'), 'Yes (usa IA)')
perguntas_ia = {}
for coluna in ['AITrust', 'AISentiment', 'AIThreat']:
    respondeu = df_h[coluna].notna() & (df_h[coluna] != NAO_INFORMADO)
    perguntas_ia[coluna] = respondeu.groupby([df_h['ano'], grupo_uso]).mean().mul(100).round(1)
perguntas_ia = pd.DataFrame(perguntas_ia).drop(index=NAO_INFORMADO, level=1)
display(perguntas_ia)

# 2 - Quanto confia quem não usa IA, no único ano em que essa pessoa foi perguntada
nao_usa_2025 = df_h[(df_h['ano'] == 2025) & (df_h['AISelect'] == "No, and I don't plan to")]
confia_nao_usa = marcar_categorias(nao_usa_2025['AITrust'], positivas=['Highly trust', 'Somewhat trust'])
print(f'2025, quem não usa nem pretende usar: {100 * confia_nao_usa.mean():.1f}% confiam na IA (n = {int(confia_nao_usa.count())})')

# %% [markdown]
# **Leitura.** O público de cada pergunta mudou de um ano para outro:
#
# - **confiança (`AITrust`):** em 2023 responderam quem usa IA e quem planeja usar; em 2024, só quem usa; em 2025, todos, inclusive quem não usa nem pretende usar;
# - **sentimento (`AISentiment`):** quem usa e quem planeja usar em 2023 e 2024; todos em 2025;
# - **ameaça (`AIThreat`):** quem usa e quem planeja usar em 2024; todos em 2025.
#
# **Decisão.** O único grupo que respondeu as três perguntas em todos os anos é quem usa IA. Por isso, confiança, sentimento e ameaça são medidos sempre entre quem usa IA. Sem esse cuidado, a comparação entre os anos misturaria mudança de opinião com mudança de público: em 2025, só 4,0% de quem não usa nem pretende usar IA confiam nela, contra 39,3% de quem usa, e esse grupo só entrou na base em 2025. O guia de análise (alerta A5) tratava essas perguntas como comparáveis entre os anos porque as categorias são as mesmas; o público, porém, não é.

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
# O gráfico mostra outra mudança: **a amostra de 2025 é mais experiente.** A mediana de anos programando passa de 11 anos (2023 e 2024) para 14 anos em 2025, e quem programa há 20 anos ou mais passa de 26% para 34,5%. Como a experiência pode estar ligada à confiança na IA (H2), parte da queda de confiança (H4) pode vir dessa mudança no perfil de quem respondeu. A H2 permite conferir isso, porque compara as faixas de experiência dentro de cada ano.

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
# Com os tipos ajustados e os valores atípicos tratados, criamos as colunas que as hipóteses usam. Quase todas são **indicadores**: valem 1 (sim), 0 (não) ou `NaN` (sem resposta). A média de um indicador é a proporção de "sim", e quem não respondeu fica fora da base sem esforço extra. Confiança, sentimento e ameaça valem só para quem usa IA, pelo motivo visto na etapa c. As regras de cada coluna estão em `FuncoesAnalise.py`, com o motivo de cada uma no próprio código.

# %%
# 1 - Uso e intensidade de uso de IA
eh_2025 = df_h['ano'] == 2025
df_h['usa_ia'] = classificar_uso_ia(df_h['AISelect'])
# A intensidade só existe em 2025: em 2023 e 2024 o 'Yes' não diz a frequência, e só os 'No' virariam "Não usa"
df_h['intensidade_uso'] = classificar_intensidade_uso(df_h['AISelect']).where(eh_2025)
df_h['intensidade_num'] = df_h['intensidade_uso'].map(ESCALA_INTENSIDADE).astype(float)
df_h['uso_diario'] = marcar_categorias(df_h['intensidade_uso'], positivas=['Diária'])

# 2 - Confiança, sentimento e ameaça, sempre entre quem usa IA
# O público dessas perguntas mudou a cada ano (etapa c); só quem usa IA respondeu nos três anos
quem_usa = df_h['usa_ia'] == 1
df_h['confia_ia'] = marcar_categorias(df_h['AITrust'], positivas=['Highly trust', 'Somewhat trust']).where(quem_usa)
df_h['sentimento_favoravel'] = marcar_categorias(df_h['AISentiment'], positivas=['Favorable', 'Very favorable']).where(quem_usa)
df_h['ameaca_ia'] = marcar_categorias(df_h['AIThreat'], positivas=['Yes']).where(quem_usa)
df_h['ameaca_incerto'] = marcar_categorias(df_h['AIThreat'], positivas=["I'm not sure"]).where(quem_usa)
df_h['ameaca_resposta'] = df_h['AIThreat'].where(quem_usa)
df_h['confianca_ia'] = df_h['confianca_ia'].where(quem_usa)
df_h['sentimento_ia'] = df_h['sentimento_ia'].where(quem_usa)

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

# %% [markdown]
# ## Como ler os resultados das hipóteses
#
# Cada hipótese compara grupos: quem está aprendendo e quem já é profissional, faixas de experiência, faixas de salário. A leitura segue sempre os mesmos quatro passos. Os números deste quadro são **ilustrativos**, não são resultados.
#
# **Passo 1 — Comparar percentuais.** Por exemplo: "entre quem está aprendendo, 15% vê a IA como ameaça; entre profissionais, 12%". A diferença é de **3 pontos percentuais (p.p.)**. Esta é a leitura principal, a que vai para o painel e para o relatório.
#
# **Passo 2 — A diferença é de verdade ou foi sorte?** Pense numa moeda: jogada 10 vezes, dar 6 caras não prova que ela é viciada; jogada 10 mil vezes, dar 6 mil caras prova. Quanto mais respostas, menos espaço para sorte. O **teste qui-quadrado** mede essa chance de ter sido sorte, e o resultado dele é o **valor-p**: quanto menor, menos provável que a diferença seja sorte (abaixo de 0,05 costuma ser considerado "de verdade"). Com dezenas de milhares de respostas, como aqui, quase toda diferença passa no teste. A exceção são os grupos pequenos do Brasil.
#
# **Passo 3 — A diferença é grande?** "De verdade" não quer dizer "importante". Uma diferença de 3 p.p. com 30 mil pessoas é real, mas pequena. O **V de Cramér** é uma nota de 0 a 1 que responde: *saber o grupo da pessoa ajuda a adivinhar a resposta dela?* Vale 0 quando não ajuda nada e 1 quando ajuda totalmente (todo mundo de um grupo responde "sim" e ninguém do outro responde).
#
# **Passo 4 — A régua.** Pela referência usual (COHEN, 1988), a relação é:
#
# | V de Cramér ou Spearman (sem o sinal) | Força da relação |
# |---|---|
# | abaixo de 0,1 | desprezível |
# | de 0,1 a 0,3 | fraca |
# | de 0,3 a 0,5 | moderada |
# | 0,5 ou mais | forte |
#
# Em pesquisas de opinião, quase tudo fica entre 0 e 0,3, e isso é normal.
#
# **E quando as duas variáveis têm ordem?** Para perguntas como "quem tem mais experiência confia menos?", usamos a **correlação de Spearman**. Imagine colocar as pessoas em duas filas, uma por anos de experiência e outra por nível de confiança. Se as duas filas ficam na mesma ordem, o valor fica perto de 1; em ordem invertida, perto de −1; sem padrão, perto de 0. A régua é a mesma, olhando o valor sem o sinal.
#
# **Glossário rápido**
#
# - **p.p. (pontos percentuais):** diferença entre dois percentuais. De 12% para 15% são 3 p.p.
# - **n:** número de pessoas que entraram na conta de um grupo. Grupos com menos de 30 pessoas são marcados como amostra pequena e não são interpretados.
# - **base:** quem entra no cálculo do percentual. Aqui, sempre quem respondeu a pergunta; em confiança, sentimento e ameaça, só quem usa IA (etapa c).
# - **valor-p:** chance de a diferença observada ser só sorte.
# - **quartil:** cada um dos quatro grupos de mesmo tamanho em que se divide uma lista ordenada (Q1 = os 25% mais baixos).
# - **mediana:** o valor do meio de uma lista ordenada. Ao contrário da média, não é puxada por poucos valores extremos.
#
# **Critério de veredito.** Cada hipótese termina com um veredito, pela direção da diferença e pela força da relação:
#
# - **sustentada:** a diferença vai na direção da hipótese e a relação é pelo menos fraca (0,1 ou mais);
# - **parcialmente sustentada:** a direção bate, mas a relação é desprezível (menos de 0,1);
# - **não sustentada:** a direção é contrária ou não há diferença.

# %%
# Funções de apoio à leitura, usadas em todas as hipóteses
def descrever_associacao(df_teste, coluna_grupo, coluna_resposta):
    """ Roda o qui-quadrado e o V de Cramér e devolve uma linha pronta para leitura. """
    resultado = testar_associacao(df_teste, coluna_grupo, coluna_resposta)
    resultado['forca'] = classificar_forca(resultado['v_cramer'])
    return resultado


def descrever_spearman(df_teste, x, y):
    """ Roda o Spearman e devolve uma linha pronta para leitura. """
    resultado = testar_spearman(df_teste, x, y)
    resultado['forca'] = classificar_forca(resultado['rho'])
    return resultado


def rotular_barras(eixo):
    """ Escreve o percentual em cima de cada barra. """
    for grupo in eixo.containers:
        eixo.bar_label(grupo, fmt='%.1f%%', fontsize=8, padding=2)


# %% [markdown]
# ## H1: aprender com a IA × só gerar código
#
# **Hipótese.** Quem usa IA também para aprender relata menos perda de confiança na própria capacidade de resolver problemas do que quem a usa apenas para gerar código.
#
# **Como testamos.** Só dá para testar em 2025, o único ano em que a pergunta sobre frustrações (`AIFrustration`) traz a opção "I’ve become less confident in my own problem-solving". Os dois grupos saem das tarefas que a pessoa faz com IA, principal ou parcialmente:
#
# - **Aprende com IA:** marcou "Learning new concepts or technologies" ou "Learning about a codebase";
# - **Só gera código:** marcou "Writing code" e nenhuma tarefa de aprendizado.
#
# A base é quem respondeu as tarefas e as frustrações. Como a pessoa pode marcar várias frustrações, os percentuais de cada grupo não somam 100%. Além da perda de confiança, a tabela mostra as outras três frustrações citadas na dissertação, para comparar.

# %%
# 1 - Percentual de cada frustração por forma de uso (consulta SQL da primeira frustração)
frustracoes = {
    'perdeu_confianca': 'Perdeu confiança',
    'frustracao_quase_certa': 'Soluções quase certas',
    'frustracao_depuracao': 'Depuração mais demorada',
    'frustracao_entender': 'Difícil entender o código',
}
partes = []
for coluna, rotulo in frustracoes.items():
    parte = calcular_percentual(df_recortes, ['ano', 'recorte', 'forma_uso'], coluna, mostrar_sql=(coluna == 'perdeu_confianca'))
    partes.append(parte.assign(indicador=rotulo))
h1 = pd.concat(partes, ignore_index=True)[['ano', 'recorte', 'forma_uso', 'indicador', 'percentual', 'n_grupo', 'amostra_pequena']]
exportar_tabela(h1, 'h1_frustracoes_por_forma_uso')
display(h1.pivot_table(index=['recorte', 'indicador'], columns='forma_uso', values='percentual'))
display(h1[h1['indicador'] == 'Perdeu confiança'])

# %%
# 2 - Diferença e força da relação (Global, 2025)
df_2025 = df_h[df_h['ano'] == 2025]
h1_global = h1[(h1['recorte'] == 'Global')].pivot(index='indicador', columns='forma_uso', values='percentual')
h1_global['diferenca_pp'] = (h1_global['Aprende com IA'] - h1_global['Só gera código']).round(1)
coluna_de = {rotulo: coluna for coluna, rotulo in frustracoes.items()}
h1_global['v_cramer'] = [descrever_associacao(df_2025, 'forma_uso', coluna_de[indicador])['v_cramer']
                         for indicador in h1_global.index]
h1_global['forca'] = h1_global['v_cramer'].map(classificar_forca)
display(h1_global.round(3))
teste_h1 = descrever_associacao(df_2025, 'forma_uso', 'perdeu_confianca')
print(teste_h1)

# %%
# 3 - Conferência: a diferença se mantém dentro de cada faixa de experiência e de cada perfil?
# Se quem aprende com IA for, em média, menos experiente, a perda de confiança pode vir da experiência, e não da forma de uso
controle_h1 = calcular_percentual(df_2025, ['faixa_experiencia', 'forma_uso'], 'perdeu_confianca')
display(controle_h1.pivot(index='faixa_experiencia', columns='forma_uso', values=['percentual', 'n_grupo']))
controle_perfil_h1 = calcular_percentual(df_2025, ['perfil', 'forma_uso'], 'perdeu_confianca')
display(controle_perfil_h1.pivot(index='perfil', columns='forma_uso', values=['percentual', 'n_grupo']))
print('Mediana de anos programando por grupo:', df_2025.groupby('forma_uso')['anos_codigo'].median().to_dict())

# %%
# 4 - Gráfico
fig, eixo = plt.subplots(figsize=(9, 4.5))
dados_grafico = h1[h1['recorte'] == 'Global']
sns.barplot(data=dados_grafico, x='indicador', y='percentual', hue='forma_uso', ax=eixo,
            order=list(frustracoes.values()), hue_order=['Aprende com IA', 'Só gera código'])
rotular_barras(eixo)
n_grupos = dados_grafico[dados_grafico['indicador'] == 'Perdeu confiança'].set_index('forma_uso')['n_grupo']
eixo.set_title(f'H1 – Frustrações com a IA por forma de uso (2025)\n'
               f'Aprende com IA: n = {n_grupos["Aprende com IA"]:,} · Só gera código: n = {n_grupos["Só gera código"]:,}'.replace(',', '.'))
eixo.set_xlabel('')
eixo.set_ylabel('% do grupo que marcou a frustração')
eixo.set_xticks(eixo.get_xticks(), [textwrap.fill(r.get_text(), 16) for r in eixo.get_xticklabels()])
eixo.legend(title='')
salvar_grafico(fig, 'h1_frustracoes_por_forma_uso')
plt.show()

# %% [markdown]
# **Leitura.** O resultado vai na direção **contrária** à hipótese. Em 2025, 25,6% de quem usa IA também para aprender diz ter ficado menos confiante na própria capacidade de resolver problemas, contra 19,7% de quem só gera código: 5,9 p.p. a mais, e não a menos. A diferença é de verdade (valor-p muito abaixo de 0,05, com 18.488 pessoas), mas a força da relação é desprezível (V de Cramér de 0,05): saber a forma de uso quase não ajuda a prever quem perde confiança. Nas outras três frustrações, os dois grupos ficam praticamente iguais (diferenças de 0,2 a 0,8 p.p.).
#
# **A diferença maior aparece na experiência.** A perda de confiança cai de cerca de 42% entre quem programa há até 4 anos para 10% a 14% entre quem programa há 20 anos ou mais. Dentro das faixas de 5 anos ou mais, quem aprende com IA continua relatando 4 a 6 p.p. mais perda de confiança, então a diferença não vem só de esse grupo ser menos experiente (mediana de 13 anos programando, contra 15). Uma leitura possível é que quem usa a IA para aprender está, por definição, em um terreno que ainda não domina, e por isso percebe melhor os próprios limites. Os dados não permitem separar causa e efeito.
#
# **Veredito: não sustentada.** Quem aprende com IA não relata menos perda de confiança, e a diferença ligada à experiência é bem maior que a ligada à forma de uso. Isso não contradiz o estudo de Shen e Tamkin (2026), que mediu aprendizado em um teste, e não a confiança declarada.

# %% [markdown]
# ## H2: anos de experiência × confiança na IA
#
# **Hipótese.** Quanto mais anos de experiência, menor a confiança na precisão das respostas da IA.
#
# **Como testamos.** A experiência vem de `anos_codigo` (anos programando, etapa b), em quatro faixas: 0-4, 5-9, 10-19 e 20 anos ou mais. A confiança é o percentual de quem confia "muito" ou "um pouco" (`AITrust`), entre quem usa IA e respondeu (etapa c). A comparação é feita dentro de cada ano, o que também ajuda a separar o efeito da experiência da mudança de perfil da amostra de 2025 (etapa d). A força da relação vem do Spearman entre os anos programando e a escala de confiança de 1 a 5.

# %%
# 1 - Percentual que confia na IA por faixa de experiência e ano
h2 = calcular_percentual(df_recortes, ['ano', 'recorte', 'faixa_experiencia'], 'confia_ia', mostrar_sql=True)
h2 = h2[['ano', 'recorte', 'faixa_experiencia', 'percentual', 'n_grupo', 'amostra_pequena']]
exportar_tabela(h2, 'h2_confianca_por_experiencia')
display(h2.pivot_table(index=['recorte', 'faixa_experiencia'], columns='ano', values='percentual', observed=True))

# %%
# 2 - Diferença entre os extremos e força da relação, por ano (Global)
testes_h2 = []
for ano in [2023, 2024, 2025]:
    linha = h2[(h2['recorte'] == 'Global') & (h2['ano'] == ano)].set_index('faixa_experiencia')['percentual']
    teste = descrever_spearman(df_h[df_h['ano'] == ano], 'anos_codigo', 'confianca_ia')
    testes_h2.append({'ano': ano, '0-4 anos': linha['0-4 anos'], '20+ anos': linha['20+ anos'],
                      'diferenca_pp': round(linha['20+ anos'] - linha['0-4 anos'], 1),
                      'rho': teste['rho'], 'n': teste['n'], 'forca': teste['forca']})
testes_h2 = pd.DataFrame(testes_h2)
display(testes_h2.round(3))

# %%
# 3 - Gráfico
fig, eixo = plt.subplots(figsize=(8, 4.5))
dados_grafico = h2[h2['recorte'] == 'Global'].copy()
dados_grafico['ano'] = dados_grafico['ano'].astype(str)
sns.pointplot(data=dados_grafico, x='faixa_experiencia', y='percentual', hue='ano', order=ORDEM_EXPERIENCIA, ax=eixo, markers='o')
eixo.set_title('H2 – % que confia na IA por anos programando')
eixo.set_xlabel('Anos programando')
eixo.set_ylabel('% que confia (muito ou um pouco)')
eixo.legend(title='Ano')
salvar_grafico(fig, 'h2_confianca_por_experiencia')
plt.show()

# %% [markdown]
# **Leitura.** Entre quem usa IA, a confiança cai conforme a experiência aumenta, nos três anos. Em 2025, 52,7% de quem programa há até 4 anos confia na IA, contra 35,5% de quem programa há 20 anos ou mais: 17,2 p.p. de diferença. Em 2023 e 2024 a diferença é de 14,8 e 13,1 p.p. A força da relação é fraca nos três anos (Spearman de −0,11 a −0,12; o sinal negativo indica que, quanto mais anos, menos confiança).
#
# De 2023 para 2025, a confiança cai dentro de todas as faixas: de 57,4% para 52,7% entre os iniciantes e de 42,6% para 35,5% entre os mais experientes. De 2024 para 2025, cai nas faixas de 5 anos ou mais e fica estável entre os iniciantes (51,8% e 52,7%). Isso indica que a queda da H4 não vem só de a amostra de 2025 ser mais experiente (etapa d). No Brasil o padrão é mais fraco e irregular (ver H5).
#
# **Veredito: sustentada.** Entre quem usa IA, quem tem mais experiência confia menos na precisão da IA, com força fraca e parecida nos três anos.

# %% [markdown]
# ## H3: quem está aprendendo × profissionais
#
# **Hipótese.** Quem está aprendendo a programar percebe a IA como ameaça à carreira com mais frequência do que os profissionais.
#
# **Como testamos.** A pergunta sobre ameaça (`AIThreat`: "Você acredita que a IA é uma ameaça ao seu emprego atual?") existe em 2024 e 2025. Entre quem usa IA (etapa c), comparamos quem marcou "I am learning to code" com quem marcou "I am a developer by profession" em `CoderProfile`; os outros perfis ficam de fora. A medida principal é o percentual que respondeu "Yes". Quem respondeu "I'm not sure" aparece à parte, porque a dúvida também diz algo sobre a percepção da carreira.

# %%
# 1 - Percentual que vê ameaça e que não tem certeza, por perfil e ano
partes = []
for coluna, rotulo in {'ameaca_ia': 'Vê ameaça', 'ameaca_incerto': 'Não tem certeza'}.items():
    parte = calcular_percentual(df_recortes, ['ano', 'recorte', 'perfil'], coluna, mostrar_sql=(coluna == 'ameaca_ia'))
    partes.append(parte.assign(indicador=rotulo))
h3 = pd.concat(partes, ignore_index=True)[['ano', 'recorte', 'perfil', 'indicador', 'percentual', 'n_grupo', 'amostra_pequena']]
exportar_tabela(h3, 'h3_ameaca_por_perfil')
display(h3.pivot_table(index=['recorte', 'indicador', 'perfil'], columns='ano', values='percentual'))

# %%
# 2 - Diferença e força da relação, por ano (Global)
testes_h3 = []
for ano in [2024, 2025]:
    linha = h3[(h3['recorte'] == 'Global') & (h3['ano'] == ano) & (h3['indicador'] == 'Vê ameaça')].set_index('perfil')
    teste = descrever_associacao(df_h[df_h['ano'] == ano], 'perfil', 'ameaca_resposta')
    teste_sim = descrever_associacao(df_h[df_h['ano'] == ano], 'perfil', 'ameaca_ia')
    testes_h3.append({'ano': ano, 'Aprendendo': linha.loc['Aprendendo', 'percentual'],
                      'Profissional': linha.loc['Profissional', 'percentual'],
                      'diferenca_pp': round(linha.loc['Aprendendo', 'percentual'] - linha.loc['Profissional', 'percentual'], 1),
                      'v_cramer': teste['v_cramer'], 'v_so_ameaca': teste_sim['v_cramer'],
                      'p_valor': teste['p_valor'], 'n': teste['n'], 'forca': teste['forca']})
testes_h3 = pd.DataFrame(testes_h3)
# A força fica guardada sem arredondar; o arredondamento é só na hora de mostrar
display(testes_h3.round(3))

# %%
# 3 - Gráfico
fig, eixo = plt.subplots(figsize=(8, 4.5))
dados_grafico = h3[h3['recorte'] == 'Global'].copy()
dados_grafico['grupo'] = dados_grafico['perfil'] + ' ' + dados_grafico['ano'].astype(str)
sns.barplot(data=dados_grafico, x='indicador', y='percentual', hue='grupo', ax=eixo,
            hue_order=['Aprendendo 2024', 'Profissional 2024', 'Aprendendo 2025', 'Profissional 2025'],
            palette=['#DD8452', '#4C72B0', '#C44E52', '#55A868'])
rotular_barras(eixo)
eixo.set_title('H3 – Percepção da IA como ameaça ao emprego, por perfil')
eixo.set_xlabel('')
eixo.set_ylabel('% do grupo')
eixo.legend(title='', bbox_to_anchor=(1.01, 1), loc='upper left')
salvar_grafico(fig, 'h3_ameaca_por_perfil')
plt.show()

# %% [markdown]
# **Leitura.** Entre quem usa IA, quem está aprendendo vê a IA como ameaça ao emprego com mais frequência: 16,8% contra 11,7% dos profissionais em 2024 (5,1 p.p.) e 21,0% contra 15,2% em 2025 (5,8 p.p.). A dúvida também é maior entre quem aprende: cerca de 30% não têm certeza, contra 19% a 22% dos profissionais. A diferença é de verdade (valor-p muito abaixo de 0,05), mas a força da relação é desprezível. Na resposta completa (sim, não e não tenho certeza), o V de Cramér é 0,09 em 2024 e 0,06 em 2025; olhando só o "sim", é 0,04 e 0,03. Parte da força vem, portanto, da dúvida maior de quem está aprendendo. A percepção de ameaça subiu nos dois grupos de 2024 para 2025.
#
# No Brasil, os grupos de quem está aprendendo e usa IA são pequenos (27 pessoas em 2024 e 24 em 2025), abaixo do mínimo de 30, e esses números não são interpretados.
#
# **Veredito: parcialmente sustentada.** A direção bate com a hipótese, mas saber se a pessoa está aprendendo ajuda pouco a prever se ela vê ameaça.

# %% [markdown]
# ## H4: o uso subiu e a confiança caiu de 2023 a 2025?
#
# **Hipótese.** De 2023 a 2025, o uso de IA cresceu enquanto a confiança nela diminuiu.
#
# **Como testamos.** Três indicadores por ano, sempre sobre quem respondeu. Confiança e sentimento são medidos só entre quem usa IA, o único grupo que recebeu essas perguntas nos três anos (etapa c):
#
# - **Usa IA:** `AISelect` harmonizado (etapa b): todo "Yes..." conta como uso, inclusive as três frequências de 2025;
# - **Confia na IA:** confia "muito" ou "um pouco" (`AITrust`);
# - **Sentimento favorável:** "favorável" ou "muito favorável" (`AISentiment`).
#
# Com só três pontos no tempo não há teste estatístico de tendência: descrevemos a direção e o tamanho da mudança em p.p. Lembrando o alerta da etapa c: em 2025, 31,5% não responderam `AISelect`.

# %%
# 1 - Os três indicadores por ano
indicadores_h4 = {'usa_ia': 'Usa IA', 'confia_ia': 'Confia na IA', 'sentimento_favoravel': 'Sentimento favorável'}
partes = []
for coluna, rotulo in indicadores_h4.items():
    parte = calcular_percentual(df_recortes, ['ano', 'recorte'], coluna, mostrar_sql=(coluna == 'usa_ia'))
    partes.append(parte.assign(indicador=rotulo))
h4 = pd.concat(partes, ignore_index=True)[['ano', 'recorte', 'indicador', 'percentual', 'n_grupo', 'amostra_pequena']]
exportar_tabela(h4, 'h4_uso_confianca_por_ano')
display(h4.pivot_table(index=['recorte', 'indicador'], columns='ano', values='percentual'))

# %%
# 2 - Variação em p.p. entre os anos (Global)
variacao_h4 = h4[h4['recorte'] == 'Global'].pivot(index='indicador', columns='ano', values='percentual')
variacao_h4['2023→2024 (p.p.)'] = (variacao_h4[2024] - variacao_h4[2023]).round(1)
variacao_h4['2024→2025 (p.p.)'] = (variacao_h4[2025] - variacao_h4[2024]).round(1)
variacao_h4['2023→2025 (p.p.)'] = (variacao_h4[2025] - variacao_h4[2023]).round(1)
display(variacao_h4)

# %%
# 3 - Gráfico
fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for eixo, recorte in zip(eixos, ['Global', 'Brasil']):
    dados_grafico = h4[h4['recorte'] == recorte]
    sns.lineplot(data=dados_grafico, x='ano', y='percentual', hue='indicador', marker='o', ax=eixo,
                 hue_order=list(indicadores_h4.values()))
    # Em cada ano, a confiança leva o rótulo abaixo do ponto se estiver abaixo do uso, e acima se estiver acima
    uso_por_ano = dados_grafico[dados_grafico['indicador'] == 'Usa IA'].set_index('ano')['percentual']
    for _, linha in dados_grafico.iterrows():
        acima_do_uso = linha['percentual'] > uso_por_ano[linha['ano']]
        if linha['indicador'] == 'Confia na IA':
            deslocamento = 7 if acima_do_uso else -13
        elif linha['indicador'] == 'Usa IA':
            confia = dados_grafico[(dados_grafico['indicador'] == 'Confia na IA') & (dados_grafico['ano'] == linha['ano'])]['percentual'].iloc[0]
            deslocamento = -13 if confia > linha['percentual'] else 7
        else:
            deslocamento = 7
        eixo.annotate(f'{linha["percentual"]:.1f}', (linha['ano'], linha['percentual']), textcoords='offset points',
                      xytext=(0, deslocamento), ha='center', fontsize=8)
    eixo.set_xticks([2023, 2024, 2025])
    eixo.set_title(f'{recorte}')
    eixo.set_xlabel('Ano da pesquisa')
    eixo.set_ylabel('% de quem respondeu')
    eixo.get_legend().remove()
fig.legend(*eixos[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.12))
fig.text(0.5, -0.17, 'Confiança e sentimento: só quem usa IA.', ha='center', fontsize=9)
fig.suptitle('H4 – Uso, confiança e sentimento em relação à IA, 2023 a 2025')
salvar_grafico(fig, 'h4_uso_confianca_por_ano')
plt.show()

# %% [markdown]
# **Leitura.** O uso sobe nos dois anos: de 44,4% em 2023 para 61,8% em 2024 e 78,5% em 2025, um aumento de 34,1 p.p. Entre quem usa IA, a confiança também cai nos dois anos: de 48,2% para 43,0% e 39,3%, uma queda de 8,9 p.p. O sentimento favorável cai de 84,8% para 76,8% e 72,6% (−12,2 p.p.).
#
# Três ressalvas. Primeiro, sem limitar a base a quem usa IA, a queda pareceria concentrada em 2025 (de 43,0% para 32,8%), porque nesse ano quem não usa IA passou a responder a pergunta de confiança (etapa c). Segundo, em 2025, 31,5% não responderam se usam IA, então parte do aumento do uso pode vir de quem ficou na amostra. Terceiro, a amostra de 2025 é mais experiente, mas a H2 mostrou que, de 2023 para 2025, a confiança cai dentro de todas as faixas de experiência, então a queda não é só mudança de perfil.
#
# O Brasil segue a mesma direção, com níveis mais altos: o uso vai de 48,2% para 85,9%, a confiança de 50,6% para 42,7% e o sentimento favorável de 91,0% para 78,6%.
#
# **Veredito: sustentada.** O uso cresce enquanto a confiança e o sentimento de quem usa caem, em ritmo parecido nos dois anos.

# %% [markdown]
# ## Contexto brasileiro: Google Trends
#
# O Google Trends mostra o interesse de busca por "ChatGPT" no Brasil numa escala de 0 a 100, em que 100 é a semana de maior procura no período. Ele entra como **contexto**, e não como prova: busca não é uso, e os valores são relativos, não contagens (limitação f da dissertação). A última semana do arquivo (13/12/2026) estava em andamento na exportação e fica fora das médias.

# %%
# 1 - Série semanal
trends_semanal = df_gt[['semana', 'interesse_busca', 'semana_incompleta']]
exportar_tabela(trends_semanal, 'trends_semanal')
pico = df_gt.loc[df_gt['interesse_busca'].idxmax()]
print('Pico:', pico['semana'].date(), '| interesse:', pico['interesse_busca'])

fig, eixo = plt.subplots(figsize=(11, 4))
completas = df_gt[~df_gt['semana_incompleta']]
eixo.plot(completas['semana'], completas['interesse_busca'], color='#4C72B0')
ultima = df_gt[df_gt['semana_incompleta']]
eixo.scatter(ultima['semana'], ultima['interesse_busca'], color='#C44E52', zorder=3, label='Semana incompleta')
eixo.axvspan(pd.Timestamp('2023-01-01'), pd.Timestamp('2025-12-31'), color='grey', alpha=0.12, label='Período do Stack Overflow (2023 a 2025)')
eixo.set_title('Interesse de busca por "ChatGPT" no Brasil (semanal, 0 a 100)')
eixo.set_xlabel('')
eixo.set_ylabel('Interesse relativo')
eixo.legend(loc='upper left')
salvar_grafico(fig, 'trends_semanal')
plt.show()

# %%
# 2 - Média anual do interesse e uso de IA declarado pelos brasileiros
trends_anual = resumir_trends_anual(df_gt)
exportar_tabela(trends_anual, 'trends_anual')
uso_brasil = h4[(h4['recorte'] == 'Brasil') & (h4['indicador'] == 'Usa IA')][['ano', 'percentual', 'n_grupo']]
uso_brasil.columns = ['ano', 'pct_usa_ia_brasil', 'n_brasil']
display(trends_anual.merge(uso_brasil, on='ano', how='left'))

# %% [markdown]
# **Leitura.** O interesse por "ChatGPT" no Brasil sai de quase zero em 2022 e cresce em ondas, com pico na semana de 30/03/2025. A média anual passa de 10,9 em 2023 para 20,6 em 2024 e 67,1 em 2025, e se mantém alta em 2026 (64,9). O uso de IA declarado pelos desenvolvedores brasileiros no Stack Overflow sobe na mesma direção: 48,2%, 66,0% e 85,9%.
#
# As duas séries crescem juntas, mas isso é só contexto. Com três pontos não dá para medir correlação, e busca não é uso: o Trends mostra o interesse da população em geral, e o Stack Overflow mostra o uso declarado por quem programa. A linha de 2021 tem uma única semana (26/12/2021).

# %%
# 3 - Interesse por estado (01/01/2022 a 13/12/2026; não pode ser recortado para 2023-2025)
codigos_uf = {
    'Acre': 'BR-AC', 'Alagoas': 'BR-AL', 'Amapá': 'BR-AP', 'Amazonas': 'BR-AM', 'Bahia': 'BR-BA', 'Ceará': 'BR-CE',
    'Distrito Federal': 'BR-DF', 'Espírito Santo': 'BR-ES', 'Goiás': 'BR-GO', 'Maranhão': 'BR-MA', 'Mato Grosso': 'BR-MT',
    'Mato Grosso do Sul': 'BR-MS', 'Minas Gerais': 'BR-MG', 'Pará': 'BR-PA', 'Paraíba': 'BR-PB', 'Paraná': 'BR-PR',
    'Pernambuco': 'BR-PE', 'Piauí': 'BR-PI', 'Rio de Janeiro': 'BR-RJ', 'Rio Grande do Norte': 'BR-RN',
    'Rio Grande do Sul': 'BR-RS', 'Rondônia': 'BR-RO', 'Roraima': 'BR-RR', 'Santa Catarina': 'BR-SC',
    'São Paulo': 'BR-SP', 'Sergipe': 'BR-SE', 'Tocantins': 'BR-TO',
}
trends_estados = df_gt_estados.assign(codigo_iso=df_gt_estados['estado'].map(codigos_uf))[['estado', 'codigo_iso', 'interesse_busca']]
assert trends_estados['codigo_iso'].notna().all(), 'Há estado sem código ISO.'
exportar_tabela(trends_estados, 'trends_estados')

fig, eixo = plt.subplots(figsize=(7, 8))
ordenado = trends_estados.sort_values('interesse_busca')
eixo.barh(ordenado['estado'], ordenado['interesse_busca'], color='#4C72B0')
eixo.bar_label(eixo.containers[0], fontsize=8, padding=2)
eixo.set_title('Interesse de busca por "ChatGPT" por estado\n(2022 a 2026, 100 = estado com maior interesse)')
eixo.set_xlabel('Interesse relativo')
salvar_grafico(fig, 'trends_estados')
plt.show()

# %% [markdown]
# **Leitura.** O interesse é maior em Tocantins (100), Acre (96) e Mato Grosso (95), e menor no Rio de Janeiro (63), no Pará (67) e em Minas Gerais (69). O Trends mede a proporção das buscas de cada estado, e não o total, por isso estados menores podem aparecer no topo. O período vai de 2022 a 2026 e não pode ser recortado para 2023-2025. A coluna `codigo_iso` (por exemplo, `BR-TO`) permite que o mapa do Looker Studio reconheça cada estado.

# %% [markdown]
# ## H6: salário × confiança e percepção de ameaça
#
# **Hipótese.** A confiança na IA e a percepção de ameaça à carreira variam conforme o salário.
#
# **Como testamos.** O salário em dólar mistura o efeito do salário com o do país: um desenvolvedor nos Estados Unidos ganha mais que um no Brasil com o mesmo perfil. Por isso a faixa salarial é o **quartil dentro do próprio país e ano**: Q1 são os 25% que ganham menos no seu país, e Q4 os 25% que ganham mais. Entram só os salários válidos da etapa d e os países com pelo menos 100 salários no ano. Confiança e ameaça são medidas entre quem usa IA (etapa c). A confiança existe nos três anos; a ameaça, só em 2024 e 2025.

# %%
# 1 - Percentual que confia e que vê ameaça, por quartil de salário e ano
partes = []
for coluna, rotulo in {'confia_ia': 'Confia na IA', 'ameaca_ia': 'Vê ameaça'}.items():
    parte = calcular_percentual(df_recortes, ['ano', 'recorte', 'faixa_salarial'], coluna, mostrar_sql=(coluna == 'confia_ia'))
    partes.append(parte.assign(indicador=rotulo))
h6 = pd.concat(partes, ignore_index=True)[['ano', 'recorte', 'faixa_salarial', 'indicador', 'percentual', 'n_grupo', 'amostra_pequena']]
exportar_tabela(h6, 'h6_por_faixa_salarial')
display(h6.pivot_table(index=['recorte', 'indicador', 'faixa_salarial'], columns='ano', values='percentual'))

# %%
# 2 - Diferença entre o quartil mais alto e o mais baixo, e força da relação (Global)
testes_h6 = []
for (indicador, coluna), anos in {('Confia na IA', 'confia_ia'): [2023, 2024, 2025], ('Vê ameaça', 'ameaca_ia'): [2024, 2025]}.items():
    for ano in anos:
        linha = h6[(h6['recorte'] == 'Global') & (h6['ano'] == ano) & (h6['indicador'] == indicador)].set_index('faixa_salarial')
        teste = descrever_associacao(df_h[df_h['ano'] == ano], 'faixa_salarial', coluna)
        testes_h6.append({'indicador': indicador, 'ano': ano, 'Q1': linha.loc['Q1', 'percentual'], 'Q4': linha.loc['Q4', 'percentual'],
                          'diferenca_pp': round(linha.loc['Q4', 'percentual'] - linha.loc['Q1', 'percentual'], 1),
                          'v_cramer': teste['v_cramer'], 'p_valor': teste['p_valor'], 'n': teste['n'], 'forca': teste['forca']})
testes_h6 = pd.DataFrame(testes_h6)
display(testes_h6.round(3))

# %%
# 3 - Gráfico
fig, eixos = plt.subplots(1, 2, figsize=(14, 5))
for eixo, indicador in zip(eixos, ['Confia na IA', 'Vê ameaça']):
    dados_grafico = h6[(h6['recorte'] == 'Global') & (h6['indicador'] == indicador)].copy()
    dados_grafico['ano'] = dados_grafico['ano'].astype(str)
    sns.barplot(data=dados_grafico, x='faixa_salarial', y='percentual', hue='ano', ax=eixo, order=['Q1', 'Q2', 'Q3', 'Q4'])
    for grupo in eixo.containers:
        eixo.bar_label(grupo, fmt='%.1f', fontsize=7, padding=2)
    eixo.set_title(f'{indicador}')
    eixo.set_xlabel('Quartil de salário dentro do país (Q1 = menores)')
    eixo.set_ylabel('% do grupo')
    eixo.legend(title='Ano', loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
fig.suptitle('H6 – Confiança na IA e percepção de ameaça por faixa salarial')
salvar_grafico(fig, 'h6_por_faixa_salarial')
plt.show()

# %%
# 4 - Conferência do efeito do país: confiança e salário mediano nos países com 300 respostas ou mais (2025)
por_pais = (df_h[df_h['ano'] == 2025].groupby('Country')
            .agg(n=('confia_ia', 'count'), pct_confia=('confia_ia', 'mean'), salario_mediano=('salario_filtrado', 'median')))
por_pais = por_pais[por_pais['n'] >= 300].sort_values('salario_mediano', ascending=False)
por_pais['pct_confia'] = (100 * por_pais['pct_confia']).round(1)
display(por_pais)
teste_paises = descrever_spearman(por_pais, 'salario_mediano', 'pct_confia')
print(f'Spearman entre os países (salário mediano × % que confia): {teste_paises["rho"]:.2f} | países: {teste_paises["n"]}')

# %% [markdown]
# **Leitura.** O salário, comparado dentro de cada país, muda pouco a confiança e a percepção de ameaça. Na confiança, quem ganha mais (Q4) confia um pouco menos que quem ganha menos (Q1): −5,2 p.p. em 2023, −3,3 p.p. em 2024 e −0,1 p.p. em 2025, ou seja, a diferença some no último ano. Na percepção de ameaça, a diferença é de −1,9 e −0,4 p.p. Em 3 das 5 comparações o valor-p fica acima de 0,05, ou seja, a diferença pode ser só sorte, e em todas a força da relação é desprezível (V de Cramér de no máximo 0,04).
#
# **O papel do país.** Na correlação direta, sem separar os países (etapa e), salário e confiança têm Spearman de −0,13 (fraca): quem ganha mais em dólar confia menos. Dentro de cada país, essa relação fica bem menor. A tabela acima ajuda a entender: entre os 17 países com pelo menos 300 respostas de confiança em 2025, os que pagam mais tendem a confiar menos na IA (Spearman de −0,50 entre os países). Nos Estados Unidos, com salário mediano de US$ 150 mil, 35,6% confiam; na Índia, com US$ 17 mil, 60,4%; no Brasil, com US$ 29 mil, 42,7%. Isso sugere que a relação está mais ligada ao país do que ao salário, mas são só 17 países, que diferem em muitas outras coisas além do salário. Comparar cada pessoa com o próprio país evitou confundir os dois efeitos.
#
# **Veredito: não sustentada.** Como a H6 não diz a direção, a regra foi exigir uma diferença de verdade (valor-p abaixo de 0,05) em todos os anos e na mesma direção. A direção se repete, mas a diferença some em 2025 e não passa no teste em 3 das 5 comparações.

# %% [markdown]
# ## H7: satisfação no trabalho × intensidade de uso
#
# **Hipótese.** Quem está menos satisfeito no trabalho usa IA com mais intensidade. A satisfação no trabalho é usada como aproximação, porque a pesquisa não mede ansiedade, pressão ou prazos (limitação e da dissertação).
#
# **Como testamos.** Só em 2025, o único ano que mede a frequência de uso. A satisfação (`JobSat`, de 0 a 10) é agrupada em baixa (0 a 5), média (6 e 7) e alta (8 a 10). A medida principal é o percentual que usa IA todos os dias em cada faixa. Também mostramos a satisfação média e mediana em cada intensidade de uso, com a consulta SQL escrita direto na célula. A força da relação vem do Spearman entre a nota de satisfação e a intensidade (0 = não usa, 3 = uso diário).

# %%
# 1 - Percentual com uso diário por faixa de satisfação
h7 = calcular_percentual(df_recortes, ['ano', 'recorte', 'faixa_satisfacao'], 'uso_diario', mostrar_sql=True)
h7 = h7[['ano', 'recorte', 'faixa_satisfacao', 'percentual', 'n_grupo', 'amostra_pequena']]
exportar_tabela(h7, 'h7_uso_diario_por_satisfacao')
display(h7)

# %%
# 2 - Satisfação média e mediana por intensidade de uso (SQL direto no DuckDB)
import duckdb

dados_h7 = df_recortes[['ano', 'recorte', 'intensidade_uso', 'satisfacao']]
consulta_h7 = """
SELECT recorte,
       intensidade_uso,
       ROUND(AVG(satisfacao), 2) AS media,
       MEDIAN(satisfacao)        AS mediana,
       COUNT(*)                  AS n
FROM dados_h7
WHERE ano = 2025
  AND intensidade_uso IS NOT NULL
  AND satisfacao IS NOT NULL
GROUP BY recorte, intensidade_uso
"""
print(consulta_h7)
h7_intensidade = duckdb.sql(consulta_h7).df()
h7_intensidade['intensidade_uso'] = pd.Categorical(h7_intensidade['intensidade_uso'], categories=ORDEM_INTENSIDADE, ordered=True)
h7_intensidade = h7_intensidade.sort_values(['recorte', 'intensidade_uso']).reset_index(drop=True)
exportar_tabela(h7_intensidade, 'h7_satisfacao_por_intensidade')
display(h7_intensidade)

# %%
# 3 - Diferença e força da relação (Global)
h7_global = h7[h7['recorte'] == 'Global'].set_index('faixa_satisfacao')['percentual']
teste_h7 = descrever_spearman(df_h[df_h['ano'] == 2025], 'satisfacao', 'intensidade_num')
print('Uso diário — baixa satisfação:', h7_global['Baixa (0-5)'], '| alta satisfação:', h7_global['Alta (8-10)'],
      '| diferença (baixa - alta):', round(h7_global['Baixa (0-5)'] - h7_global['Alta (8-10)'], 1), 'p.p.')
print(teste_h7)

# %%
# 4 - Gráfico
fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))
dados_grafico = h7[h7['recorte'] == 'Global']
sns.barplot(data=dados_grafico, x='faixa_satisfacao', y='percentual', ax=eixos[0], order=ORDEM_SATISFACAO, color='#4C72B0')
rotular_barras(eixos[0])
eixos[0].set_title('% que usa IA todos os dias, por satisfação no trabalho')
eixos[0].set_xlabel('Satisfação no trabalho')
eixos[0].set_ylabel('% com uso diário')
dados_grafico = h7_intensidade[h7_intensidade['recorte'] == 'Global']
sns.barplot(data=dados_grafico, x='intensidade_uso', y='media', ax=eixos[1], order=ORDEM_INTENSIDADE, color='#55A868')
for grupo in eixos[1].containers:
    eixos[1].bar_label(grupo, fmt='%.2f', fontsize=8, padding=2)
eixos[1].set_title('Satisfação média (0 a 10), por intensidade de uso')
eixos[1].set_xlabel('Intensidade de uso de IA')
eixos[1].set_ylabel('Satisfação média')
n_h7 = f'{teste_h7["n"]:,}'.replace(',', '.')
fig.suptitle(f'H7 – Satisfação no trabalho e uso de IA (2025, n = {n_h7})')
salvar_grafico(fig, 'h7_satisfacao_e_uso')
plt.show()

# %% [markdown]
# **Leitura.** O resultado vai na direção contrária à hipótese, mas a diferença é mínima. Em 2025, 48,3% de quem está pouco satisfeito no trabalho usa IA todos os dias, contra 49,5% dos medianamente satisfeitos e 51,9% dos muito satisfeitos: quem está mais satisfeito usa um pouco mais, e não menos (3,6 p.p.). A satisfação média quase não muda entre as intensidades de uso, de 7,11 a 7,29. O Spearman é de 0,03, desprezível: saber a satisfação da pessoa não ajuda a prever quanto ela usa IA. No Brasil, a faixa de baixa satisfação usa mais (63,4% contra 58,7%), mas com só 101 pessoas nessa faixa.
#
# **Veredito: não sustentada.** A satisfação no trabalho não está ligada à intensidade de uso. Como ela é só uma aproximação de pressão e desconforto (limitação e), isso não descarta que prazos e cobranças influenciem o uso.

# %% [markdown]
# ## H5: o Brasil segue o padrão global?
#
# **Hipótese.** Os respondentes brasileiros seguem o mesmo padrão observado na amostra global.
#
# **Como testamos.** Repetimos o indicador principal de cada hipótese para o Brasil e comparamos com o Global, lado a lado. A tabela traz a diferença em p.p. (Brasil menos Global) e o `n` do grupo brasileiro. Grupos com menos de 30 pessoas são marcados e não entram na leitura. Para o veredito, olhamos se a **direção** de cada comparação principal é a mesma no Brasil e no Global: por exemplo, se a confiança também cai com a experiência entre os brasileiros. Só entram no veredito as hipóteses em que o Global mostrou uma diferença para o Brasil seguir (H1 a H4); na H6 e na H7 a diferença global é quase zero, e não há direção para seguir.

# %%
# 1 - Indicador principal de cada hipótese, Brasil e Global lado a lado
blocos_h5 = [
    ('H1', h1[h1['indicador'] == 'Perdeu confiança'].rename(columns={'forma_uso': 'grupo'})),
    ('H2', h2.rename(columns={'faixa_experiencia': 'grupo'}).assign(indicador='Confia na IA')),
    ('H3', h3[h3['indicador'] == 'Vê ameaça'].rename(columns={'perfil': 'grupo'})),
    ('H4', h4.assign(grupo='Todos')),
    ('H6', h6.rename(columns={'faixa_salarial': 'grupo'})),
    ('H7', h7.rename(columns={'faixa_satisfacao': 'grupo'}).assign(indicador='Uso diário')),
]
longo_h5 = pd.concat([bloco.assign(hipotese=hipotese, grupo=bloco['grupo'].astype(str))
                      [['hipotese', 'indicador', 'ano', 'grupo', 'recorte', 'percentual', 'n_grupo', 'amostra_pequena']]
                      for hipotese, bloco in blocos_h5], ignore_index=True)
global_h5 = longo_h5[longo_h5['recorte'] == 'Global'].drop(columns=['recorte', 'n_grupo', 'amostra_pequena'])
brasil_h5 = longo_h5[longo_h5['recorte'] == 'Brasil'].drop(columns='recorte')
h5 = global_h5.merge(brasil_h5, on=['hipotese', 'indicador', 'ano', 'grupo'], how='left', suffixes=('_global', '_brasil'))
h5 = h5.rename(columns={'n_grupo': 'n_brasil'})
h5['diferenca_pp'] = (h5['percentual_brasil'] - h5['percentual_global']).round(1)
h5 = h5[['hipotese', 'indicador', 'ano', 'grupo', 'percentual_global', 'percentual_brasil', 'diferenca_pp', 'n_brasil', 'amostra_pequena']]
exportar_tabela(h5, 'h5_brasil_global')
display(h5)


# %%
# 2 - A direção de cada comparação principal é a mesma no Brasil?
def comparar_direcao(hipotese, descricao, tabela, filtro, grupo_a, grupo_b, coluna_grupo):
    """ Calcula a diferença (grupo_a - grupo_b) no Global e no Brasil e diz se as duas vão na mesma direção. """
    linhas = []
    for recorte in ['Global', 'Brasil']:
        parte = tabela[filtro(tabela) & (tabela['recorte'] == recorte)].set_index(coluna_grupo)
        linhas.append((round(parte.loc[grupo_a, 'percentual'] - parte.loc[grupo_b, 'percentual'], 1),
                       bool(parte.loc[[grupo_a, grupo_b], 'amostra_pequena'].any()),
                       int(parte.loc[[grupo_a, grupo_b], 'n_grupo'].min())))
    (dif_global, _, _), (dif_brasil, pequena, menor_n) = linhas
    return {'hipotese': hipotese, 'comparacao': descricao, 'diferenca_global_pp': dif_global, 'diferenca_brasil_pp': dif_brasil,
            'menor_n_brasil': menor_n, 'amostra_pequena': pequena, 'mesma_direcao': bool(np.sign(dif_global) == np.sign(dif_brasil))}


direcoes = [comparar_direcao('H1', 'Perdeu confiança: aprende − só código (2025)', h1,
                             lambda t: (t['indicador'] == 'Perdeu confiança'), 'Aprende com IA', 'Só gera código', 'forma_uso')]
for ano in [2023, 2024, 2025]:
    direcoes.append(comparar_direcao('H2', f'Confia: 20+ anos − 0-4 anos ({ano})', h2, lambda t, a=ano: t['ano'] == a,
                                     '20+ anos', '0-4 anos', 'faixa_experiencia'))
for ano in [2024, 2025]:
    direcoes.append(comparar_direcao('H3', f'Vê ameaça: aprendendo − profissional ({ano})', h3,
                                     lambda t, a=ano: (t['ano'] == a) & (t['indicador'] == 'Vê ameaça'), 'Aprendendo', 'Profissional', 'perfil'))
for indicador in ['Usa IA', 'Confia na IA']:
    direcoes.append(comparar_direcao('H4', f'{indicador}: 2025 − 2023', h4, lambda t, i=indicador: t['indicador'] == i, 2025, 2023, 'ano'))
for (indicador, anos) in {'Confia na IA': [2023, 2024, 2025], 'Vê ameaça': [2024, 2025]}.items():
    for ano in anos:
        direcoes.append(comparar_direcao('H6', f'{indicador}: Q4 − Q1 ({ano})', h6,
                                         lambda t, a=ano, i=indicador: (t['ano'] == a) & (t['indicador'] == i), 'Q4', 'Q1', 'faixa_salarial'))
direcoes.append(comparar_direcao('H7', 'Uso diário: satisfação baixa − alta (2025)', h7, lambda t: t['ano'] == 2025,
                                 'Baixa (0-5)', 'Alta (8-10)', 'faixa_satisfacao'))
direcoes = pd.DataFrame(direcoes)
display(direcoes)
# Só entram as hipóteses em que o Global mostrou uma diferença para o Brasil seguir (H1 a H4) e grupos com n suficiente
validas = direcoes[direcoes['hipotese'].isin(['H1', 'H2', 'H3', 'H4']) & ~direcoes['amostra_pequena']]
print(f'Comparações contadas (H1 a H4, n suficiente no Brasil): {len(validas)} | mesma direção: {int(validas["mesma_direcao"].sum())}')
print(validas.groupby('hipotese')['mesma_direcao'].agg(['sum', 'count']))

# %%
# 3 - Gráfico: indicadores de H4 e diferenças principais, Brasil × Global
fig, eixo = plt.subplots(figsize=(10, 5.5))
grafico_h5 = validas.melt(id_vars=['comparacao'], value_vars=['diferenca_global_pp', 'diferenca_brasil_pp'],
                          var_name='recorte', value_name='diferenca_pp')
grafico_h5['recorte'] = grafico_h5['recorte'].map({'diferenca_global_pp': 'Global', 'diferenca_brasil_pp': 'Brasil'})
sns.barplot(data=grafico_h5, y='comparacao', x='diferenca_pp', hue='recorte', ax=eixo, hue_order=['Global', 'Brasil'],
            palette=['#4C72B0', '#55A868'])
eixo.axvline(0, color='black', linewidth=0.8)
eixo.set_title('H5 – Diferença principal de cada hipótese, Global × Brasil (em p.p.)')
eixo.set_xlabel('Diferença em pontos percentuais')
eixo.set_ylabel('')
eixo.legend(title='')
salvar_grafico(fig, 'h5_brasil_global')
plt.show()

# %% [markdown]
# **Leitura.** O Brasil segue o padrão global em parte: das 6 comparações que entram no veredito (H1 a H4, com `n` suficiente), 4 vão na mesma direção.
#
# - **Segue:** o uso cresce e a confiança de quem usa cai (H4). Quem aprende com IA também relata mais perda de confiança (H1), com a diferença ainda maior, de 15,1 p.p., mas com só 71 pessoas no grupo "só gera código".
# - **Não segue:** a confiança não cai com a experiência em 2023 e 2024 (H2). Em 2025 ela cai, mas menos que no global: 7,3 p.p., contra 17,2 p.p. Os brasileiros com 20 anos ou mais de experiência confiam mais que os do resto do mundo: 44,1% contra 35,5% em 2025.
# - **Fica de fora:** na H3, os grupos brasileiros de quem está aprendendo e usa IA têm 27 e 24 pessoas, abaixo do mínimo. Na H6 e na H7, as diferenças globais são quase zero; elas aparecem na tabela, mas não entram na conta.
#
# Os níveis também são diferentes. Os brasileiros usam mais IA (85,9% contra 78,5% em 2025), confiam mais (42,7% contra 39,3%) e têm sentimento mais favorável (78,6% contra 72,6%). Isso combina com o que a H6 mostrou entre países: países com salários menores em dólar tendem a confiar mais na IA.
#
# **Veredito: parcialmente sustentada.** O Brasil acompanha a tendência no tempo (mais uso e menos confiança), mas não a diferença por experiência: o profissional experiente brasileiro confia mais na IA do que o experiente do resto do mundo.

# %% [markdown]
# ## Etapa e: análise de correlação entre variáveis
#
# A última etapa olha, de uma vez, como as variáveis numéricas e ordinais andam juntas. Usamos o Spearman em todos os pares, porque a maioria das variáveis é uma escala com ordem (confiança, sentimento, satisfação, intensidade de uso), e o salário é muito assimétrico. Cada par usa as pessoas que responderam as duas perguntas, por isso o `n` muda de um par para outro: a intensidade de uso só existe em 2025, e a satisfação, em 2024 e 2025.

# %%
# 1 - Spearman entre todos os pares
variaveis_correlacao = {
    'anos_codigo': 'Anos programando',
    'confianca_ia': 'Confiança na IA (1-5)',
    'sentimento_ia': 'Sentimento sobre IA (1-5)',
    'satisfacao': 'Satisfação no trabalho (0-10)',
    'salario_filtrado': 'Salário anual (US$)',
    'intensidade_num': 'Intensidade de uso (0-3)',
}
pares = []
nomes = list(variaveis_correlacao)
for i, x in enumerate(nomes):
    for y in nomes[i + 1:]:
        teste = testar_spearman(df_h, x, y)
        pares.append({'variavel_x': variaveis_correlacao[x], 'variavel_y': variaveis_correlacao[y],
                      'rho': round(teste['rho'], 3), 'n': teste['n'], 'forca': classificar_forca(teste['rho'])})
correlacao = pd.DataFrame(pares)
exportar_tabela(correlacao[['variavel_x', 'variavel_y', 'rho', 'n']], 'correlacao_spearman')
display(correlacao.sort_values('rho', key=abs, ascending=False))

# %%
# 2 - Mapa de calor
rotulos = list(variaveis_correlacao.values())
matriz = pd.DataFrame(np.eye(len(rotulos)), index=rotulos, columns=rotulos)
for _, linha in correlacao.iterrows():
    matriz.loc[linha['variavel_x'], linha['variavel_y']] = linha['rho']
    matriz.loc[linha['variavel_y'], linha['variavel_x']] = linha['rho']
fig, eixo = plt.subplots(figsize=(8, 6.5))
sns.heatmap(matriz, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, ax=eixo,
            mask=np.triu(np.ones_like(matriz, dtype=bool), k=1), cbar_kws={'label': 'Spearman (−1 a 1)'})
eixo.set_title('Etapa e – Correlação de Spearman entre as variáveis')
eixo.grid(False)
salvar_grafico(fig, 'correlacao_spearman')
plt.show()

# %% [markdown]
# **Leitura.** As relações mais fortes estão entre as próprias atitudes sobre IA:
#
# - **sentimento e intensidade de uso: 0,49 (moderada).** Quem usa IA com mais frequência tem uma visão mais favorável dela;
# - **confiança e sentimento: 0,42 (moderada)**, e **confiança e intensidade de uso: 0,32 (moderada)**;
# - **anos programando e salário: 0,43 (moderada)**, o esperado: mais experiência, salário maior.
#
# Nos pares com confiança ou sentimento, entram só pessoas que usam IA (etapa c), então ali a intensidade vai de mensal a diária. As relações com a experiência são fracas e negativas: quem programa há mais tempo confia menos na IA (−0,13) e a usa com menos intensidade (−0,13). A relação entre salário e confiança (−0,13) parece mais ligada ao país, como sugeriu a H6. A satisfação no trabalho quase não se relaciona com as atitudes sobre IA (todas abaixo de 0,09).
#
# Há uma aparente contradição com a H4. No tempo, o uso cresce enquanto a confiança de quem usa cai; mas, dentro de 2025, quem usa com mais frequência confia mais. As duas coisas podem ser verdade ao mesmo tempo se o uso se espalhou também para quem desconfia da ferramenta, por exemplo por exigência do trabalho. A pesquisa não pergunta o motivo do uso, então isso fica como hipótese para estudos futuros. E correlação não é causa: não dá para saber se usar mais gera confiança ou se quem confia usa mais.

# %% [markdown]
# ## Resumo dos achados
#
# A tabela abaixo junta o resultado de cada hipótese. O veredito segue o critério explicado em "Como ler os resultados": a direção da diferença e a força da relação. Para a H4, que tem só três pontos no tempo, o veredito olha só a direção do uso e da confiança. Para a H5, olha quantas comparações de H1 a H4 vão na mesma direção no Brasil e no Global. Para a H6, que não diz a direção, exige uma diferença de verdade em todos os anos e na mesma direção.

# %%
# 1 - Veredito de cada hipótese, calculado a partir dos resultados acima
def definir_veredito(direcao_bate, valor_forca):
    """ Aplica o critério de veredito: a direção precisa bater com a hipótese, e a força separa sustentada de parcial. """
    if not direcao_bate:
        return 'Não sustentada'
    return 'Sustentada' if abs(valor_forca) >= 0.1 else 'Parcialmente sustentada'


def formatar(valor, casas=1):
    """ Escreve um número com vírgula decimal, como no texto. """
    return f'{valor:.{casas}f}'.replace('.', ',')


dif_h1 = h1_global.loc['Perdeu confiança', 'diferenca_pp']
veredito_h1 = definir_veredito(dif_h1 < 0, teste_h1['v_cramer'])
veredito_h2 = definir_veredito((testes_h2['rho'] < 0).all(), testes_h2['rho'].abs().min())
veredito_h3 = definir_veredito((testes_h3['diferenca_pp'] > 0).all(), testes_h3['v_cramer'].max())
uso_subiu = variacao_h4.loc['Usa IA', '2023→2025 (p.p.)'] > 0
confianca_caiu = variacao_h4.loc['Confia na IA', '2023→2025 (p.p.)'] < 0
veredito_h4 = 'Sustentada' if (uso_subiu and confianca_caiu) else 'Não sustentada'
mesma_direcao, comparacoes = int(validas['mesma_direcao'].sum()), len(validas)
veredito_h5 = 'Sustentada' if mesma_direcao == comparacoes else ('Parcialmente sustentada' if mesma_direcao > comparacoes / 2 else 'Não sustentada')
h6_consistente = all((testes_h6[testes_h6['indicador'] == i]['p_valor'] < 0.05).all() and
                     testes_h6[testes_h6['indicador'] == i]['diferenca_pp'].apply(np.sign).nunique() == 1
                     for i in ['Confia na IA', 'Vê ameaça'])
veredito_h6 = definir_veredito(h6_consistente, testes_h6['v_cramer'].max())
dif_h7 = h7_global['Baixa (0-5)'] - h7_global['Alta (8-10)']
veredito_h7 = definir_veredito(teste_h7['rho'] < 0, teste_h7['rho'])

# 2 - Confiança dos mais experientes em 2025, Brasil e Global (usada no achado da H5)
mais_experientes_2025 = h2[(h2['ano'] == 2025) & (h2['faixa_experiencia'] == '20+ anos')].set_index('recorte')['percentual']
brasil_20_2025, global_20_2025 = mais_experientes_2025['Brasil'], mais_experientes_2025['Global']

# 3 - Tabela de resumo
resumo_hipoteses = pd.DataFrame([
    {'hipotese': 'H1', 'enunciado': 'Quem usa IA também para aprender relata menos perda de confiança do que quem só gera código',
     'resultado': veredito_h1,
     'achado': f'Direção contrária: {formatar(h1_global.loc["Perdeu confiança", "Aprende com IA"])}% de quem aprende com IA perdeu confiança, '
               f'contra {formatar(h1_global.loc["Perdeu confiança", "Só gera código"])}% de quem só gera código ({formatar(dif_h1)} p.p. a mais). '
               f'A diferença ligada à experiência é maior: cerca de 42% perdem confiança com até 4 anos programando, contra 10% a 14% com 20 anos ou mais.',
     'medida': f'V de Cramér = {formatar(teste_h1["v_cramer"], 2)}', 'forca_relacao': classificar_forca(teste_h1['v_cramer']),
     'n': teste_h1['n'], 'anos': '2025', 'ressalva': 'Só existe em 2025; mede confiança declarada, não aprendizado.'},
    {'hipotese': 'H2', 'enunciado': 'Quanto mais anos de experiência, menor a confiança na IA',
     'resultado': veredito_h2,
     'achado': f'Em 2025, {formatar(testes_h2.iloc[2]["0-4 anos"])}% de quem programa há até 4 anos confia na IA, contra '
               f'{formatar(testes_h2.iloc[2]["20+ anos"])}% de quem programa há 20 anos ou mais ({formatar(testes_h2.iloc[2]["diferenca_pp"])} p.p.). '
               f'O padrão se repete nos três anos, e de 2023 para 2025 a confiança cai dentro de todas as faixas.',
     'medida': f'Spearman de {formatar(testes_h2["rho"].max(), 2)} a {formatar(testes_h2["rho"].min(), 2)}',
     'forca_relacao': classificar_forca(testes_h2['rho'].abs().min()), 'n': int(testes_h2['n'].sum()), 'anos': '2023-2025',
     'ressalva': 'Confiança medida entre quem usa IA; experiência medida por anos programando, não por anos de trabalho.'},
    {'hipotese': 'H3', 'enunciado': 'Quem está aprendendo percebe a IA como ameaça com mais frequência do que os profissionais',
     'resultado': veredito_h3,
     'achado': f'Em 2025, {formatar(testes_h3.iloc[1]["Aprendendo"])}% de quem está aprendendo vê ameaça, contra '
               f'{formatar(testes_h3.iloc[1]["Profissional"])}% dos profissionais ({formatar(testes_h3.iloc[1]["diferenca_pp"])} p.p.; '
               f'{formatar(testes_h3.iloc[0]["diferenca_pp"])} p.p. em 2024), entre quem usa IA. A dúvida também é maior: cerca de 30% não têm certeza, contra 19% a 22%.',
     'medida': f'V de Cramér = {formatar(testes_h3["v_cramer"].iloc[1], 2)} (2025) e {formatar(testes_h3["v_cramer"].iloc[0], 2)} (2024) na resposta completa; '
               f'{formatar(testes_h3["v_so_ameaca"].iloc[1], 2)} e {formatar(testes_h3["v_so_ameaca"].iloc[0], 2)} só em vê ameaça',
     'forca_relacao': classificar_forca(testes_h3['v_cramer'].max()), 'n': int(testes_h3['n'].sum()), 'anos': '2024-2025',
     'ressalva': 'Parte da força vem da dúvida (não tenho certeza); no Brasil, os grupos de quem aprende têm menos de 30 pessoas.'},
    {'hipotese': 'H4', 'enunciado': 'De 2023 a 2025, o uso de IA cresceu enquanto a confiança diminuiu',
     'resultado': veredito_h4,
     'achado': f'O uso foi de {formatar(variacao_h4.loc["Usa IA", 2023])}% para {formatar(variacao_h4.loc["Usa IA", 2025])}% '
               f'(+{formatar(variacao_h4.loc["Usa IA", "2023→2025 (p.p.)"])} p.p.). Entre quem usa IA, a confiança foi de {formatar(variacao_h4.loc["Confia na IA", 2023])}% '
               f'para {formatar(variacao_h4.loc["Confia na IA", 2025])}% ({formatar(variacao_h4.loc["Confia na IA", "2023→2025 (p.p.)"])} p.p.), '
               f'com queda nos dois anos, e o sentimento favorável caiu {formatar(-variacao_h4.loc["Sentimento favorável", "2023→2025 (p.p.)"])} p.p.',
     'medida': 'Variação em p.p. (três pontos, sem teste)', 'forca_relacao': 'não se aplica',
     'n': int(h4[(h4['recorte'] == 'Global') & (h4['indicador'] == 'Usa IA')]['n_grupo'].sum()), 'anos': '2023-2025',
     'ressalva': 'O público da pergunta de confiança mudou a cada ano, por isso a base é quem usa IA; 31,5% não responderam o uso em 2025.'},
    {'hipotese': 'H5', 'enunciado': 'Os respondentes brasileiros seguem o mesmo padrão da amostra global',
     'resultado': veredito_h5,
     'achado': f'{mesma_direcao} de {comparacoes} comparações de H1 a H4 vão na mesma direção. O Brasil segue a tendência no tempo (mais uso, menos confiança), '
               f'mas a confiança cai menos com a experiência: {formatar(brasil_20_2025)}% dos brasileiros com 20 anos ou mais confiam, contra {formatar(global_20_2025)}% no global (2025).',
     'medida': f'{mesma_direcao} de {comparacoes} comparações na mesma direção', 'forca_relacao': 'não se aplica',
     'n': int(respondentes[respondentes['recorte'] == 'Brasil']['n_respondentes'].sum()), 'anos': '2023-2025',
     'ressalva': '825 respostas brasileiras em 2025; H3 fica fora por grupos pequenos, e H6 e H7 por não terem diferença global.'},
    {'hipotese': 'H6', 'enunciado': 'A confiança na IA e a percepção de ameaça variam conforme o salário',
     'resultado': veredito_h6,
     'achado': f'Dentro de cada país, quem ganha mais confia um pouco menos, mas a diferença entre os 25% que ganham mais e os 25% que ganham menos fica entre '
               f'{formatar(testes_h6["diferenca_pp"].min())} e {formatar(testes_h6["diferenca_pp"].max())} p.p., some em 2025 e não passa no teste em '
               f'{int((testes_h6["p_valor"] >= 0.05).sum())} de {len(testes_h6)} comparações. '
               f'Entre países, os que pagam mais tendem a confiar menos (Spearman de {formatar(teste_paises["rho"], 2)}), o que sugere uma relação mais ligada ao país.',
     'medida': f'V de Cramér até {formatar(testes_h6["v_cramer"].max(), 2)}', 'forca_relacao': classificar_forca(testes_h6['v_cramer'].max()),
     'n': int(testes_h6[testes_h6['indicador'] == 'Confia na IA']['n'].sum()), 'anos': '2023-2025 (ameaça: 2024-2025)',
     'ressalva': 'Só países com 100 salários válidos ou mais no ano.'},
    {'hipotese': 'H7', 'enunciado': 'Quem está menos satisfeito no trabalho usa IA com mais intensidade',
     'resultado': veredito_h7,
     'achado': f'Direção contrária e diferença mínima: {formatar(h7_global["Baixa (0-5)"])}% dos pouco satisfeitos usam IA todos os dias, '
               f'contra {formatar(h7_global["Alta (8-10)"])}% dos muito satisfeitos ({formatar(dif_h7)} p.p.).',
     'medida': f'Spearman = {formatar(teste_h7["rho"], 2)}', 'forca_relacao': classificar_forca(teste_h7['rho']),
     'n': teste_h7['n'], 'anos': '2025', 'ressalva': 'Satisfação é só uma aproximação de pressão e prazos.'},
])
exportar_tabela(resumo_hipoteses, 'resumo_hipoteses')
display(resumo_hipoteses[['hipotese', 'resultado', 'medida', 'forca_relacao', 'n', 'anos']])
for _, linha in resumo_hipoteses.iterrows():
    print(f'{linha["hipotese"]} ({linha["resultado"]}): {linha["achado"]}')

# %% [markdown]
# ### Síntese
#
# Os dados confirmam o quadro misto que a dissertação antecipava. O uso de IA cresce, mas a ferramenta não ganha a confiança de quem a usa, e o efeito sobre o profissional depende mais de quem ele é do que de como usa a IA.
#
# 1. **O uso cresce e a confiança de quem usa cai (H4).** De 2023 a 2025, o uso subiu 34,1 p.p. e, entre quem usa IA, a confiança caiu 8,9 p.p., em ritmo parecido nos dois anos.
# 2. **Quem tem mais experiência confia menos (H2).** A diferença entre quem programa há até 4 anos e quem programa há 20 ou mais fica entre 13 e 17 p.p. nos três anos.
# 3. **A perda de confiança em si mesmo é, sobretudo, um fenômeno de quem tem pouca experiência (H1).** Cerca de 4 em cada 10 pessoas com até 4 anos programando dizem ter ficado menos confiantes na própria capacidade de resolver problemas. Usar a IA para aprender não aparece ligado a menos perda de confiança: quem aprende com ela relata um pouco mais.
# 4. **Quem está aprendendo sente mais ameaça e mais dúvida sobre a carreira (H3),** mas a diferença para os profissionais é pequena.
# 5. **Salário e satisfação no trabalho quase não explicam a confiança ou o uso (H6 e H7).** A diferença que aparece no salário parece estar mais ligada ao país.
# 6. **O Brasil usa mais e confia mais (H5).** A confiança dos brasileiros cai no tempo como no resto do mundo, mas cai menos com a experiência.
#
# **O que isso sugere** (detalhado no relatório de insights):
#
# - **Para quem aprende:** a fase inicial é a que mais pesa na confiança. Usar a IA para aprender não basta; vale combinar com prática sem IA e com revisão do código gerado.
# - **Para empresas:** medir só a adoção não diz se a equipe se desenvolve. A confiança mais baixa entre os mais experientes sugere que eles veem limites que a produtividade percebida esconde.
# - **Para cursos e bootcamps:** reforçar depuração e avaliação crítica do código gerado, já que, entre quem usa IA para aprender ou para gerar código, 77% se frustram com soluções "quase certas" e quase metade diz que depurar código de IA demora mais.

# %% [markdown]
# ## Registro de decisões
#
# Todas as decisões tomadas na análise, com o motivo, o efeito e onde foram aplicadas. A regra prática é a mesma da limpeza: o dado original é preservado, e cada decisão gera uma coluna nova ou um filtro explícito.

# %%
registro_decisoes = pd.DataFrame([
    ("'Não informado' fica fora da base de todo percentual", 'Contar quem não respondeu como resposta distorceria os percentuais',
     'O n de cada grupo é quem respondeu; a taxa de ausência aparece na etapa c', 'Etapa c e todas as hipóteses'),
    ('Ausentes não são preenchidos', 'Preencher inventaria opiniões, que são o que se quer medir', 'Nenhum valor imputado', 'Etapa c'),
    ("'Less than 1 year' vira 0,5", 'É o ponto médio entre 0 e 1', 'Cai na faixa 0-4 anos de qualquer jeito', 'Etapa b (anos_codigo)'),
    ("'More than 50 years' vira 51", 'O 51 é só um rótulo para "mais de 50"; mantém a ordem sem inventar valor',
     'A coluna não tem média; H2 usa faixas e Spearman usa a ordem', 'Etapa b (anos_codigo)'),
    ('Em 2025, anos programando acima de 50 viram 51', 'Em 2025 a resposta ia de 1 a 100, sem a opção "mais de 50"; a régua precisa ser a mesma',
     '178 respostas de 2025 passam a valer 51', 'Etapa d (anos_codigo)'),
    ('Anos programando acima da idade máxima da faixa etária viram NaN, antes do teto de 51', 'São respostas impossíveis; o teto antes da regra as esconderia',
     '97 respostas (25, 18 e 54 por ano), 0,05% das válidas, saem da H2 e da correlação', 'Etapa d (anos_codigo)'),
    ('JobSat convertida para número', 'A H7 precisa de média, mediana e correlação; o guia mantinha como texto', 'Coluna satisfacao (0 a 10)', 'Etapa b'),
    ('AITrust e AISentiment em escala de 1 a 5, na ordem da pergunta', 'Permite a correlação de Spearman, que só usa a ordem',
     'Colunas confianca_ia e sentimento_ia; os percentuais usam as categorias', 'Etapa b'),
    ("'Unsure' fica fora da escala de sentimento", '"Não tenho certeza" é falta de opinião, não um ponto entre favorável e desfavorável',
     'Essas respostas ficam fora da correlação; entram na base do sentimento favorável', 'Etapa b'),
    ('Confiança, sentimento e ameaça medidos só entre quem usa IA',
     'O público dessas perguntas mudou a cada ano (confiança: quem usa e quem planeja usar em 2023, só quem usa em 2024, todos em 2025); só quem usa IA respondeu nos três anos',
     'Os anos ficam comparáveis; quem não usa IA (4,0% confiam em 2025) sai da base. Sem isso, a queda da confiança pareceria concentrada em 2025',
     'Etapa c; H2, H3, H4, H5, H6 e correlação'),
    ('Salário válido entre US$ 1.000 e o percentil 99 de cada ano', 'Abaixo, valores que parecem mensais ou erro; acima, milhões que distorcem',
     'Saem 1.137, 780 e 963 salários (2,4% a 4,0%)', 'Etapa d (salario_filtrado)'),
    ('Regra do IQR não usada no salário', 'Cortaria salários reais acima de cerca de US$ 220 mil, comuns nos Estados Unidos', 'Nenhum', 'Etapa d'),
    ('AnnualCompensation não usada', 'Está em moeda local e não é comparável entre países', 'Só ConvertedCompYearly entra', 'Etapa d'),
    ('WorkExp não usada', 'Falta em mais da metade das respostas de 2023 e 2024', 'A experiência vem de YearsCode', 'Etapas c e d'),
    ('Uso de IA harmonizado em sim/não', 'Em 2025 a pergunta passou a medir frequência', 'Todo "Yes..." conta como uso nos três anos', 'Etapa b e H4'),
    ('Intensidade de uso só em 2025, com "No, but I plan to soon" em "Não usa"', 'Só 2025 mede frequência; quem planeja usar ainda não usa',
     'Quatro níveis: não usa, mensal ou rara, semanal, diária', 'H7'),
    ('Grupos da H1: aprende com IA × só gera código', 'Aprender = marcou aprender conceitos ou sobre um código; só código = marcou escrever código e nenhuma tarefa de aprendizado',
     '18.820 pessoas nos dois grupos; 3.384 que só fazem outras tarefas ficam de fora', 'H1'),
    ('Perfis da H3: aprendendo × profissional', 'São os dois perfis que a hipótese compara', 'Os outros perfis ficam de fora', 'H3'),
    ('Quartil de salário dentro do país e ano, com 100 salários ou mais', 'O salário em dólar mistura salário e país', 'Países pequenos ficam fora da H6', 'H6'),
    ('Faixas de satisfação: baixa (0-5), média (6-7), alta (8-10)', 'Grupos de tamanho razoável e fáceis de ler', 'Base da H7', 'H7'),
    ('Grupos com menos de 30 pessoas marcados como amostra pequena', 'Com poucos casos, uma pessoa muda muito o percentual', 'Coluna amostra_pequena; não são interpretados', 'Todas as tabelas'),
    ('Leitura principal em p.p.; força da relação (V de Cramér e Spearman) como apoio', 'Com amostras grandes quase tudo passa no teste; a força diz se a diferença importa',
     'Régua de Cohen (1988): desprezível, fraca, moderada, forte', 'Todas as hipóteses'),
    ('Critério de veredito por direção e força (0,1)', 'Torna o veredito explícito e igual para todas as hipóteses',
     'H4 olha só a direção; H5 a maioria das comparações; H6 exige diferença em todos os anos', 'Resumo dos achados'),
    ('H5 conta só as comparações de H1 a H4', 'Na H6 e na H7 a diferença global é quase zero: não há direção para o Brasil seguir',
     'H6 e H7 aparecem na tabela do Brasil, mas não entram no veredito', 'H5'),
    ('Força da relação guardada sem arredondar', 'Arredondar duas vezes (3 casas e depois 2) pode mudar o último dígito',
     'O texto e o resumo mostram o mesmo valor', 'H1, H2, H3 e H6'),
    ('Conferências extras em H1 (experiência e perfil) e H6 (países)', 'Testar a explicação alternativa mais óbvia de cada resultado',
     'Sustentam as leituras; não geram tabela nova no painel', 'H1 e H6'),
    ('Última semana do Trends fora das médias', 'Estava em andamento na exportação (13/12/2026)', 'Média anual com semanas completas', 'Google Trends'),
    ('Termos relacionados do Trends fora', 'O arquivo não foi limpo e quase não tem conteúdo', 'Nenhum', 'Google Trends'),
    ('Trends só como contexto, sem correlação com o Stack Overflow', 'Busca não é uso, e três pontos não sustentam correlação', 'Comparação lado a lado, sem teste', 'Google Trends'),
], columns=['decisao', 'motivo', 'efeito', 'onde'])
exportar_tabela(registro_decisoes, 'registro_decisoes')
display(registro_decisoes)

# %% [markdown]
# ## Roteiro do painel no Looker Studio
#
# Cada CSV de `dados_painel/` vira uma aba na planilha "Painel – IA e desenvolvedores", no Google Planilhas. No Looker Studio, cada aba é uma fonte de dados. As tabelas já trazem o percentual calculado na base certa, então os gráficos só precisam somar ou mostrar a coluna `percentual`, sem campos calculados. Nas tabelas com a coluna `recorte`, um controle de filtro Global/Brasil vale para a página toda.
#
# | Página | Aba (fonte de dados) | Gráfico sugerido | Filtros |
# |---|---|---|---|
# | 1. Abertura: pergunta e amostra | `geral_respondentes_por_ano` | Barras por ano e cartões com o n | `recorte` |
# | 2. Tendência (H4) e Brasil no Google | `h4_uso_confianca_por_ano` | Linhas por ano, uma por indicador | `recorte` |
# | | `trends_semanal` | Série temporal (`semana` como data) | — |
# | | `trends_anual` | Barras por ano | — |
# | | `trends_estados` | Mapa geográfico (`codigo_iso` como subdivisão de país) | — |
# | 3. Desenvolvimento e carreira (H1 e H3) | `h1_frustracoes_por_forma_uso` | Barras agrupadas: indicador × forma de uso | `recorte` |
# | | `h3_ameaca_por_perfil` | Barras agrupadas: perfil × ano | `recorte`, `indicador` |
# | 4. Quem confia (H2 e H6) | `h2_confianca_por_experiencia` | Linhas: faixa de experiência × ano | `recorte` |
# | | `h6_por_faixa_salarial` | Barras: quartil × ano | `recorte`, `indicador` |
# | 5. Satisfação e uso (H7) | `h7_uso_diario_por_satisfacao` | Barras por faixa de satisfação | `recorte` |
# | | `h7_satisfacao_por_intensidade` | Tabela com média e mediana | `recorte` |
# | 6. Brasil × Global (H5) | `h5_brasil_global` | Tabela com mapa de calor em `diferenca_pp` | `hipotese` |
# | 7. Achados e ações | `resumo_hipoteses` | Tabela: hipótese, resultado, achado | — |
# | Apêndice: qualidade dos dados | `aed_ausentes`, `correlacao_spearman`, `registro_decisoes` | Tabelas | `ano` |
#
# **Cuidados no painel**
#
# - Mostrar o `n_grupo` junto do percentual (por exemplo, como dica de ferramenta) e esconder ou marcar as linhas com `amostra_pequena`.
# - Nas frustrações da H1, não usar barras empilhadas em 100%: uma pessoa pode marcar várias frustrações.
# - Usar a agregação "Média" ou "Máximo" na coluna `percentual`, nunca "Soma", quando o gráfico juntar linhas.
# - O Trends é contexto: deixar escrito na página que busca não é uso.
