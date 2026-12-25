""" Módulo com as funções usadas na análise exploratória dos dados do Stack Overflow (2023 a 2025) e do Google Trends.

Cada função faz uma única transformação e explica no docstring o motivo da regra escolhida.
As colunas originais nunca são alteradas: as funções devolvem uma coluna nova, que o notebook guarda ao lado da original.
As regras são testadas em tests/, para que um erro aqui não chegue aos resultados. """

import numpy as np
import pandas as pd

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


def converter_anos_codigo(serie):
    """ Converte YearsCode de texto para número, ainda sem teto.

    Em 2023 e 2024 a resposta era uma lista de 1 a 50 com duas opções em texto. 'Less than 1 year' vira 0,5,
    o ponto médio entre 0 e 1. 'More than 50 years' vira 51, que é só um rótulo para "mais de 50": o menor inteiro
    acima de 50. Ele mantém a ordem sem inventar um valor real. O teto fica para depois da regra da idade. """
    texto = serie.replace({'Less than 1 year': '0.5', 'More than 50 years': '51'})
    return pd.to_numeric(texto, errors='coerce').astype(float)


def aplicar_coerencia_idade(anos, idade):
    """ Remove os anos programando que passam da idade máxima da faixa etária da pessoa.

    Alguém de 18 a 24 anos que diz programar há 30 anos deu uma resposta impossível. A regra é aplicada sobre o valor
    original, antes do teto de 51: se o teto viesse antes, quem respondeu 100 aos 45-54 anos viraria 51 e passaria.
    Igual ao limite é mantido. """
    limite = idade.map(LIMITE_IDADE)
    return anos.where(~(anos > limite), np.nan)


def limitar_anos_codigo(anos, teto=51):
    """ Aplica o teto de 51 anos programando.

    Em 2025 a pergunta passou a aceitar números de 1 a 100, sem a opção 'More than 50 years'. Para usar a mesma régua
    de 2023 e 2024, que termina em "mais de 50", tudo acima de 50 vira 51. """
    return anos.clip(upper=teto)


def converter_satisfacao(serie):
    """ Converte JobSat para número.

    A pergunta já pedia uma nota de 0 a 10, que a limpeza guardou como texto. A conversão só lê o texto como número.
    'Não informado' vira NaN. """
    return pd.to_numeric(serie, errors='coerce').astype(float)


def codificar_confianca(serie):
    """ Transforma AITrust numa escala de 1 a 5, na ordem da pergunta.

    O número só é usado na correlação de Spearman, que olha a ordem e ignora a distância entre os níveis.
    Por isso tratar "Somewhat" e "Highly" como degraus do mesmo tamanho não afeta o resultado. """
    return serie.map(ESCALA_CONFIANCA).astype(float)


def codificar_sentimento(serie):
    """ Transforma AISentiment numa escala de 1 a 5, na ordem da pergunta.

    'Indifferent' é uma posição (nem a favor nem contra) e vale 3. 'Unsure' fica de fora (NaN), porque
    "não tenho certeza" é falta de opinião, e não um ponto entre favorável e desfavorável. """
    return serie.map(ESCALA_SENTIMENTO).astype(float)
