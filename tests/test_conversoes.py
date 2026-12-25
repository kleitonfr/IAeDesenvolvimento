import numpy as np
import pandas as pd
from FuncoesAnalise import (converter_anos_codigo, aplicar_coerencia_idade, limitar_anos_codigo,
                            converter_satisfacao, codificar_confianca, codificar_sentimento)

def lista(serie):
    return [None if pd.isna(v) else v for v in serie]

def test_converter_anos_codigo_textos_e_numeros():
    s = pd.Series(['Less than 1 year', 'More than 50 years', '10', '73', '100', 'Não informado', None])
    assert lista(converter_anos_codigo(s)) == [0.5, 51.0, 10.0, 73.0, 100.0, None, None]

def test_coerencia_idade_remove_impossiveis_e_mantem_limite():
    anos = pd.Series([30.0, 20.0, 34.0, 35.0, 60.0, 70.0, 5.0])
    idade = pd.Series(['18-24 years old', '18-24 years old', '25-34 years old', '25-34 years old',
                       '65 years or older', 'Prefer not to say', 'Under 18 years old'])
    assert lista(aplicar_coerencia_idade(anos, idade)) == [None, 20.0, 34.0, None, 60.0, 70.0, 5.0]

def test_coerencia_vem_antes_do_teto():
    # 45-54 anos com 100 anos programando: impossível, não pode virar 51
    anos = converter_anos_codigo(pd.Series(['100', '52']))
    idade = pd.Series(['45-54 years old', '65 years or older'])
    resultado = limitar_anos_codigo(aplicar_coerencia_idade(anos, idade))
    assert lista(resultado) == [None, 51.0]

def test_converter_satisfacao():
    assert lista(converter_satisfacao(pd.Series(['0', '10', '7', 'Não informado', None]))) == [0.0, 10.0, 7.0, None, None]

def test_codificar_confianca():
    s = pd.Series(['Highly distrust', 'Somewhat distrust', 'Neither trust nor distrust',
                   'Somewhat trust', 'Highly trust', 'Não informado'])
    assert lista(codificar_confianca(s)) == [1.0, 2.0, 3.0, 4.0, 5.0, None]

def test_codificar_sentimento_unsure_fica_fora():
    s = pd.Series(['Very unfavorable', 'Unfavorable', 'Indifferent', 'Favorable', 'Very favorable', 'Unsure', 'Não informado'])
    assert lista(codificar_sentimento(s)) == [1.0, 2.0, 3.0, 4.0, 5.0, None, None]
