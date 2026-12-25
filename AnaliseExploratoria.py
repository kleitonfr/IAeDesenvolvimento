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
# - **base:** quem entra no cálculo do percentual. Aqui, sempre quem respondeu a pergunta.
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
h1_global['v_cramer'] = [round(descrever_associacao(df_2025, 'forma_uso', coluna_de[indicador])['v_cramer'], 3)
                         for indicador in h1_global.index]
h1_global['forca'] = h1_global['v_cramer'].map(classificar_forca)
display(h1_global)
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
# **O que pesa mais é a experiência.** A perda de confiança cai de cerca de 42% entre quem programa há até 4 anos para 10% a 14% entre quem programa há 20 anos ou mais. Dentro das faixas de 5 anos ou mais, quem aprende com IA continua relatando 4 a 6 p.p. mais perda de confiança, então a diferença não vem só de esse grupo ser menos experiente (mediana de 13 anos programando, contra 15). Uma leitura possível é que quem usa a IA para aprender está, por definição, em um terreno que ainda não domina, e por isso percebe melhor os próprios limites. Os dados não permitem separar causa e efeito.
#
# **Veredito: não sustentada.** A forma de uso não protege a confiança; a experiência, sim. Isso não contradiz o estudo de Shen e Tamkin (2026), que mediu aprendizado em um teste, e não a confiança declarada.

# %% [markdown]
# ## H2: anos de experiência × confiança na IA
#
# **Hipótese.** Quanto mais anos de experiência, menor a confiança na precisão das respostas da IA.
#
# **Como testamos.** A experiência vem de `anos_codigo` (anos programando, etapa b), em quatro faixas: 0-4, 5-9, 10-19 e 20 anos ou mais. A confiança é o percentual de quem confia "muito" ou "um pouco" (`AITrust`), sobre quem respondeu. A comparação é feita dentro de cada ano, o que também ajuda a separar o efeito da experiência da mudança de perfil da amostra de 2025 (etapa d). A força da relação vem do Spearman entre os anos programando e a escala de confiança de 1 a 5.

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
                      'rho': round(teste['rho'], 3), 'n': teste['n'], 'forca': teste['forca']})
testes_h2 = pd.DataFrame(testes_h2)
display(testes_h2)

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
# **Leitura.** A confiança na IA cai conforme a experiência aumenta, nos três anos. Em 2025, 48,2% de quem programa há até 4 anos confia na IA, contra 27,9% de quem programa há 20 anos ou mais: 20,3 p.p. de diferença. Em 2023 e 2024 a diferença é de 17,7 e 13,1 p.p. A força da relação é fraca nos três anos (Spearman de −0,12 a −0,14; o sinal negativo indica que, quanto mais anos, menos confiança).
#
# Dentro de cada faixa, a confiança também cai de 2024 para 2025: de 51,8% para 48,2% entre os iniciantes e de 38,7% para 27,9% entre os mais experientes. Isso indica que a queda da H4 não vem só de a amostra de 2025 ser mais experiente (etapa d): ela acontece em todas as faixas, e é maior entre os mais experientes. No Brasil o padrão é mais fraco e irregular (ver H5).
#
# **Veredito: sustentada.** Quem tem mais experiência confia menos na precisão da IA, e a diferença aumentou em 2025.

# %% [markdown]
# ## H3: quem está aprendendo × profissionais
#
# **Hipótese.** Quem está aprendendo a programar percebe a IA como ameaça à carreira com mais frequência do que os profissionais.
#
# **Como testamos.** A pergunta sobre ameaça (`AIThreat`: "Você acredita que a IA é uma ameaça ao seu emprego atual?") existe em 2024 e 2025. Comparamos quem marcou "I am learning to code" com quem marcou "I am a developer by profession" em `CoderProfile`; os outros perfis ficam de fora. A medida principal é o percentual que respondeu "Yes". Quem respondeu "I'm not sure" aparece à parte, porque a dúvida também diz algo sobre a percepção da carreira.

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
    teste = descrever_associacao(df_h[df_h['ano'] == ano], 'perfil', 'AIThreat')
    testes_h3.append({'ano': ano, 'Aprendendo': linha.loc['Aprendendo', 'percentual'],
                      'Profissional': linha.loc['Profissional', 'percentual'],
                      'diferenca_pp': round(linha.loc['Aprendendo', 'percentual'] - linha.loc['Profissional', 'percentual'], 1),
                      'v_cramer': round(teste['v_cramer'], 3), 'p_valor': teste['p_valor'], 'n': teste['n'], 'forca': teste['forca']})
testes_h3 = pd.DataFrame(testes_h3)
display(testes_h3)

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
# **Leitura.** Quem está aprendendo vê a IA como ameaça ao emprego com mais frequência: 17,2% contra 11,6% dos profissionais em 2024 (5,6 p.p.) e 22,2% contra 14,8% em 2025 (7,4 p.p.). A dúvida também é maior entre quem aprende: cerca de 30% não tem certeza, contra 19% a 21% dos profissionais. A diferença é de verdade (valor-p muito abaixo de 0,05), mas a força da relação é desprezível (V de Cramér de 0,09 em 2024 e 0,08 em 2025), perto do limite de 0,1. A percepção de ameaça subiu nos dois grupos de 2024 para 2025.
#
# No Brasil, os grupos de quem está aprendendo são pequenos (44 pessoas em 2024 e 37 em 2025). Com esse tamanho, uma única pessoa muda o percentual em 2 a 3 p.p., e esses números não são interpretados.
#
# **Veredito: parcialmente sustentada.** A direção bate com a hipótese, mas saber se a pessoa está aprendendo ajuda pouco a prever se ela vê ameaça.

# %% [markdown]
# ## H4: o uso subiu e a confiança caiu de 2023 a 2025?
#
# **Hipótese.** De 2023 a 2025, o uso de IA cresceu enquanto a confiança nela diminuiu.
#
# **Como testamos.** Três indicadores por ano, sempre sobre quem respondeu:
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
    for _, linha in dados_grafico.iterrows():
        deslocamento = -13 if linha['indicador'] == 'Confia na IA' else 7
        eixo.annotate(f'{linha["percentual"]:.1f}', (linha['ano'], linha['percentual']), textcoords='offset points',
                      xytext=(0, deslocamento), ha='center', fontsize=8)
    eixo.set_xticks([2023, 2024, 2025])
    eixo.set_title(f'{recorte}')
    eixo.set_xlabel('Ano da pesquisa')
    eixo.set_ylabel('% de quem respondeu')
    eixo.get_legend().remove()
fig.legend(*eixos[0].get_legend_handles_labels(), loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.12))
fig.suptitle('H4 – Uso, confiança e sentimento em relação à IA, 2023 a 2025')
salvar_grafico(fig, 'h4_uso_confianca_por_ano')
plt.show()

# %% [markdown]
# **Leitura.** O uso sobe nos dois anos: de 44,4% em 2023 para 61,8% em 2024 e 78,5% em 2025, um aumento de 34,1 p.p. A confiança fica estável de 2023 para 2024 (42,2% e 43,0%) e cai 10,2 p.p. em 2025, para 32,8%. O sentimento favorável cai nos dois anos, de 76,3% para 59,7% (−16,6 p.p.).
#
# Duas ressalvas. Primeiro, em 2025, 31,5% não responderam se usam IA, então parte do aumento pode vir de quem ficou na amostra. Segundo, a amostra de 2025 é mais experiente, mas a H2 mostrou que a confiança cai dentro de todas as faixas de experiência, então a queda não é só mudança de perfil.
#
# O Brasil segue a mesma direção, com níveis mais altos: o uso vai de 48,2% para 85,9%, a confiança de 45,2% para 39,2% e o sentimento favorável de 82,0% para 71,2%.
#
# **Veredito: sustentada.** O uso cresce enquanto a confiança e o sentimento caem, com a queda concentrada em 2025.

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
