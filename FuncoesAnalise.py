""" Módulo com as funções usadas na análise exploratória dos dados do Stack Overflow (2023 a 2025) e do Google Trends.

As colunas originais nunca são alteradas, assim as funções devolvem uma coluna nova, que o notebook guarda ao lado da original. """

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

# Marcador usado na limpeza para a pergunta que existia no ano, mas ficou sem resposta.
NAO_INFORMADO = 'Não informado'


# 1 - Conversões de tipo

# Idade máxima de cada faixa etária. Quem diz programar há mais anos do que a idade máxima da própria faixa
# deu uma resposta impossível. As faixas '65 years or older' e 'Prefer not to say' não têm limite superior.
LIMITE_IDADE = {
    'Under 18 years old': 17,
    '18-24 years old': 24,
    '25-34 years old': 34,
    '35-44 years old': 44,
    '45-54 years old': 54,
    '55-64 years old': 64,
}

# As escalas seguem a ordem das próprias perguntas, do mais negativo ao mais positivo, com o meio valendo 3.
ESCALA_CONFIANCA = {
    'Highly distrust': 1,
    'Somewhat distrust': 2,
    'Neither trust nor distrust': 3,
    'Somewhat trust': 4,
    'Highly trust': 5,
}

ESCALA_SENTIMENTO = {
    'Very unfavorable': 1,
    'Unfavorable': 2,
    'Indifferent': 3,
    'Favorable': 4,
    'Very favorable': 5,
}


def converter_anos_codigo(coluna):
    """ Converte YearsCode de texto para número, ainda sem teto.

    Em 2023 e 2024 a resposta era uma lista de 1 a 50 com duas opções em texto. 'Less than 1 year' vira 0,5,
    o ponto médio entre 0 e 1. 'More than 50 years' vira 51, que é só um rótulo para "mais de 50", ou seja, o menor inteiro acima de 50. Ele mantém a ordem sem inventar um valor real. O teto fica para depois da regra da idade. """
    texto = coluna.replace({'Less than 1 year': '0.5', 'More than 50 years': '51'})
    return pd.to_numeric(texto, errors='coerce').astype(float)


def aplicar_coerencia_idade(anos_programando, idade):
    """ Remove os anos programando que passam da idade máxima da faixa etária da pessoa.

    Alguém de 18 a 24 anos que diz programar há 30 anos deu uma resposta impossível. A regra é aplicada sobre o value
    original, antes do teto de 51: se o teto viesse antes, quem respondeu 100 aos 45-54 anos viraria 51 e passaria.
    Igual ao limite é mantido. """
    limite = idade.map(LIMITE_IDADE)
    return anos_programando.where(~(anos_programando > limite), np.nan)


def limitar_anos_codigo(anos_programando, teto=51):
    """ Aplica o teto de 51 anos programando.

    Em 2025 a pergunta passou a aceitar números de 1 a 100, sem a opção 'More than 50 years'. Para usar a mesma régua
    de 2023 e 2024, que termina em "mais de 50", tudo acima de 50 vira 51. """
    return anos_programando.clip(upper=teto)


def converter_satisfacao(coluna):
    """ Converte JobSat para número.

    A pergunta já pedia uma nota de 0 a 10, que a limpeza guardou como texto. A conversão só lê o texto como número.
    'Não informado' vira NaN. """
    return pd.to_numeric(coluna, errors='coerce').astype(float)


def codificar_confianca(coluna):
    """ Transforma AITrust numa escala de 1 a 5, na ordem da pergunta.

    O número só é usado na correlação de Spearman, que olha a ordem e ignora a distância entre os níveis.
    Por isso tratar "Somewhat" e "Highly" como degraus do mesmo tamanho não afeta o resultado. """
    return coluna.map(ESCALA_CONFIANCA).astype(float)


def codificar_sentimento(coluna):
    """ Transforma AISentiment numa escala de 1 a 5, na ordem da pergunta.

    'Indifferent' é uma posição (nem a favor nem contra) e vale 3. 'Unsure' fica de fora (NaN), porque
    "não tenho certeza" é falta de opinião, e não um ponto entre favorável e desfavorável. """
    return coluna.map(ESCALA_SENTIMENTO).astype(float)


# 2 - Classificações e marcações usadas nas hipóteses

def _respondida(coluna):
    """ Indica onde a pergunta tem resposta: nem NaN (pergunta inexistente no ano) nem 'Não informado'. """
    return coluna.notna() & (coluna != NAO_INFORMADO)


def classificar_uso_ia(coluna):
    """ Cria a coluna "usa IA: sim/não" a partir de AISelect.

    Em 2023 e 2024 a resposta era 'Yes' ou 'No...'. Em 2025 virou frequência de uso ('Yes, I use AI tools daily',
    'weekly', 'monthly or infrequently'). Para comparar os três anos, todo 'Yes...' vale 1 e todo 'No...' vale 0. """
    resultado = pd.Series(np.nan, index=coluna.index)
    resultado[coluna.str.startswith('Yes', na=False)] = 1.0
    resultado[coluna.str.startswith('No', na=False)] = 0.0
    return resultado


ORDEM_INTENSIDADE = ['Não usa', 'Mensal ou rara', 'Semanal', 'Diária']
ESCALA_INTENSIDADE = {'Não usa': 0, 'Mensal ou rara': 1, 'Semanal': 2, 'Diária': 3}


def classificar_intensidade_uso(coluna):
    """ Classifica a intensidade de uso de IA, que só existe em 2025.

    'No, but I plan to soon' entra em "Não usa" junto com "No, and I don't plan to", porque a pessoa ainda não usa.
    O 'Yes' de 2023 e 2024 não diz a frequência e fica NaN. """
    intensidade = coluna.map({
        'Yes, I use AI tools daily': 'Diária',
        'Yes, I use AI tools weekly': 'Semanal',
        'Yes, I use AI tools monthly or infrequently': 'Mensal ou rara',
    })
    intensidade[coluna.str.startswith('No', na=False)] = 'Não usa'
    return intensidade


def marcar_categorias(coluna, positivas, ignorar=()):
    """ Marca 1 nas respostas que estão em 'positivas' e 0 nas demais respostas, para ter uma base de comparação.

    Quem não respondeu (NaN ou 'Não informado') fica NaN e sai da base do percentual. As categorias em 'ignorar'
    também ficam NaN, para quando uma resposta não deve contar na base. """
    resultado = pd.Series(np.nan, index=coluna.index)
    resultado[_respondida(coluna)] = 0.0
    resultado[coluna.isin(positivas)] = 1.0
    resultado[coluna.isin(list(ignorar))] = np.nan
    return resultado


ORDEM_EXPERIENCIA = ['0-4 anos', '5-9 anos', '10-19 anos', '20+ anos']


def classificar_faixa_experiencia(anos):
    """ Agrupa os anos programando em quatro faixas. Quem tem 51 (mais de 50) ou 100 cai em '20+ anos' do mesmo jeito. """
    return pd.cut(anos, bins=[0, 5, 10, 20, np.inf], right=False, labels=ORDEM_EXPERIENCIA)


def classificar_perfil(coluna):
    """ Separa quem está aprendendo a programar dos desenvolvedores de profissão (H3). Os outros perfis ficam de fora. """
    return coluna.map({'I am learning to code': 'Aprendendo', 'I am a developer by profession': 'Profissional'})


ORDEM_SATISFACAO = ['Baixa (0-5)', 'Média (6-7)', 'Alta (8-10)']


def classificar_faixa_satisfacao(nota):
    """ Agrupa a satisfação no trabalho (0 a 10) em baixa (0 a 5), média (6 e 7) e alta (8 a 10). """
    return pd.cut(nota, bins=[-0.5, 5.5, 7.5, 10.5], labels=ORDEM_SATISFACAO)


def marcar_opcoes(df, colunas, trechos):
    """ Marca quem escolheu alguma das opções procuradas numa pergunta de resposta múltipla (opções separadas por ';').

    A busca é por um trecho do texto, e não pela opção inteira: algumas opções usam o apóstrofo tipográfico (I’ve),
    e comparar o texto completo falharia. Vale 1 se alguma das colunas tem algum dos trechos, 0 se a pessoa respondeu
    mas não escolheu nenhum, e NaN se ela não respondeu nenhuma das colunas. """
    respondeu = pd.Series(False, index=df.index)
    escolheu = pd.Series(False, index=df.index)
    for coluna in colunas:
        respondeu = respondeu | _respondida(df[coluna])
        for trecho in trechos:
            escolheu = escolheu | df[coluna].str.contains(trecho, regex=False, na=False)
    resultado = pd.Series(np.nan, index=df.index)
    resultado[respondeu] = 0.0
    resultado[escolheu] = 1.0
    return resultado


def classificar_forma_uso(aprender, codigo):
    """ Define os dois grupos da H1.

    'Aprende com IA' é quem usa IA para aprender conceitos novos ou sobre um código. 'Só gera código' é quem usa IA
    para escrever código e não marcou nenhuma tarefa de aprendizado. Quem só faz outras tarefas fica de fora. """
    resultado = pd.Series(np.nan, index=aprender.index, dtype=object)
    resultado[aprender == 1] = 'Aprende com IA'
    resultado[(codigo == 1) & (aprender == 0)] = 'Só gera código'
    return resultado


# 3 - Salário, testes estatísticos, percentuais em SQL, Google Trends e exportação

def filtrar_salario(col_salario, col_ano, minimo=1000, percentil=0.99):
    """ Mantém só os salários anuais (em dólar) entre US$ 1.000 e o percentil 99 de cada ano.

    Abaixo de US$ 1.000 por ano há valores que parecem salário mensal ou erro de digitação, e acima do percentil 99
    aparecem valores de dezenas de milhões, que distorcem qualquer comparação. O percentil é calculado ano a ano,
    sobre todos os salários informados naquele ano. """
    limite = col_salario.groupby(col_ano).transform(lambda s: s.quantile(percentil))
    return col_salario.where((col_salario >= minimo) & (col_salario <= limite), np.nan)


def classificar_faixa_salarial(col_salario, col_pais, col_ano, minimo_respostas=100):
    """ Divide os salários em quartis (Q1 = 25% mais baixos) dentro de cada país e ano.

    O salário em dólar mistura o efeito do salário com o do país: um desenvolvedor nos EUA ganha mais que um no Brasil com o mesmo perfil. Comparando cada pessoa só com o próprio país, esse efeito sai da conta. Países com menos de 100 salários válidos no ano ficam de fora, porque quartis com tão poucas pessoas não são confiáveis. """
    
    dados = pd.DataFrame({'salario': col_salario, 'pais': col_pais, 'ano': col_ano})
    dados = dados[dados['salario'].notna() & _respondida(dados['pais'])]
    tamanho = dados.groupby(['pais', 'ano'])['salario'].transform('size')
    dados = dados[tamanho >= minimo_respostas]
    
    faixa = dados.groupby(['pais', 'ano'])['salario'].transform(
        lambda s: pd.qcut(s.rank(method='first'), 4, labels=['Q1', 'Q2', 'Q3', 'Q4']).astype(str))
    resultado = pd.Series(np.nan, index=col_salario.index, dtype=object)
    resultado[faixa.index] = faixa
    return resultado


def testar_associacao(df, coluna_grupo, coluna_resposta):
    """ Mede se a resposta muda conforme o grupo (qui-quadrado) e quão forte é essa relação (V de Cramér, de 0 a 1).

    O qui-quadrado responde "a diferença pode ser só sorte?". Com dezenas de milhares de respostas quase tudo passa,
    por isso o V de Cramér responde a pergunta que importa: "saber o grupo ajuda a adivinhar a resposta?".
    A correção de Yates fica desligada para que uma relação perfeita dê exatamente 1. """
    
    dados = df[[coluna_grupo, coluna_resposta]].dropna()
    dados = dados[(dados[coluna_grupo] != NAO_INFORMADO) & (dados[coluna_resposta] != NAO_INFORMADO)]
    tabela = pd.crosstab(dados[coluna_grupo], dados[coluna_resposta])
    qui2, p_valor, _, _ = chi2_contingency(tabela, correction=False)
    n = int(tabela.to_numpy().sum())
    menor_lado = min(tabela.shape)
    
    v_cramer = float(np.sqrt(qui2 / (n * (menor_lado - 1))))
    return {'qui2': float(qui2), 'p_valor': float(p_valor), 'v_cramer': v_cramer, 'n': n}


def testar_spearman(df, x, y):
    """ Mede se duas escalas com ordem andam juntas (Spearman, de -1 a 1).

    Funciona como colocar as pessoas em duas filas, uma por cada escala: se as filas ficam na mesma ordem, o valor
    fica perto de 1; em ordem invertida, perto de -1; sem padrão, perto de 0. Só entram os pares completos. """
    
    dados = df[[x, y]].dropna()
    rho, p_valor = spearmanr(dados[x], dados[y])
    return {'rho': float(rho), 'p_valor': float(p_valor), 'n': int(len(dados))}


def calcular_percentual(df, grupos, indicador, mostrar_sql=False):
    """ Calcula, em SQL, o percentual de 1 do indicador em cada grupo, sobre quem respondeu.

    O indicador vale 1 (sim), 0 (não) ou NaN (sem resposta), então a média dele é a proporção de "sim". Quem não
    respondeu fica fora da base, e o n_grupo diz quantas pessoas entraram na conta. Grupos com menos de 30 pessoas
    são marcados como amostra pequena e não devem ser interpretados. """
    
    colunas = ', '.join(f'"{g}"' for g in grupos)
    filtros = ' AND '.join([f'"{indicador}" IS NOT NULL'] + [f'"{g}" IS NOT NULL' for g in grupos])
    consulta = (f'SELECT {colunas},\n'
                f'       ROUND(100 * AVG("{indicador}"), 1) AS percentual,\n'
                f'       COUNT("{indicador}") AS n_grupo\n'
                f'FROM dados\n'
                f'WHERE {filtros}\n'
                f'GROUP BY {colunas}\n'
                f'ORDER BY {colunas}')
    if mostrar_sql:
        print(consulta)
    conexao = duckdb.connect()
    conexao.register('dados', df[grupos + [indicador]])
    tabela = conexao.execute(consulta).df()
    conexao.close()
    tabela['n_grupo'] = tabela['n_grupo'].astype(int)
    tabela['amostra_pequena'] = tabela['n_grupo'] < 30
    return tabela


def resumir_trends_anual(df_gt):
    """ Calcula a média anual do interesse de busca, sem a última semana, que estava incompleta na exportação. """
    completas = df_gt[~df_gt['semana_incompleta']]
    resumo = completas.groupby(completas['semana'].dt.year)['interesse_busca'].agg(['mean', 'size']).reset_index()
    resumo.columns = ['ano', 'interesse_medio', 'semanas']
    resumo['ano'] = resumo['ano'].astype(int)
    resumo['interesse_medio'] = resumo['interesse_medio'].round(1)
    resumo['semanas'] = resumo['semanas'].astype(int)
    return resumo


def exportar_tabela(tabela, nome, pasta='dados_painel'):
    """ Grava uma tabela do painel em CSV (UTF-8, separador vírgula, decimal ponto, sem índice) e devolve o caminho. """
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)
    caminho = destino / f'{nome}.csv'
    tabela.to_csv(caminho, index=False, encoding='utf-8')
    return caminho


def classificar_forca(valor):
    """ Traduz a força de uma relação (V de Cramér ou Spearman) em palavras, pela régua de Cohen (1988).

    Abaixo de 0,1 a relação é desprezível, de 0,1 a 0,3 é fraca, de 0,3 a 0,5 é moderada e acima de 0,5 é forte.
    O sinal do Spearman só diz a direção, então a régua usa o valor sem sinal. """
    if pd.isna(valor):
        return 'não se aplica'
    forca = abs(valor)
    if forca < 0.1:
        return 'desprezível'
    if forca < 0.3:
        return 'fraca'
    if forca < 0.5:
        return 'moderada'
    return 'forte'
