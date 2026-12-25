import numpy as np
import pandas as pd
from FuncoesAnalise import (classificar_uso_ia, classificar_intensidade_uso, marcar_categorias,
                            classificar_faixa_experiencia, classificar_perfil, classificar_faixa_satisfacao,
                            marcar_opcoes, classificar_forma_uso)

def lista(serie):
    return [None if pd.isna(v) else v for v in serie]

def test_uso_ia_harmoniza_anos():
    s = pd.Series(['Yes', 'Yes, I use AI tools daily', 'No, but I plan to soon', "No, and I don't plan to", 'Não informado'])
    assert lista(classificar_uso_ia(s)) == [1.0, 1.0, 0.0, 0.0, None]

def test_intensidade_uso():
    s = pd.Series(['Yes, I use AI tools daily', 'Yes, I use AI tools weekly', 'Yes, I use AI tools monthly or infrequently',
                   'No, but I plan to soon', "No, and I don't plan to", 'Yes', 'Não informado'])
    assert lista(classificar_intensidade_uso(s)) == ['Diária', 'Semanal', 'Mensal ou rara', 'Não usa', 'Não usa', None, None]

def test_marcar_categorias_confianca_e_ameaca():
    confia = marcar_categorias(pd.Series(['Highly trust', 'Somewhat trust', 'Highly distrust', 'Neither trust nor distrust', 'Não informado']),
                               positivas=['Highly trust', 'Somewhat trust'])
    assert lista(confia) == [1.0, 1.0, 0.0, 0.0, None]
    ameaca = marcar_categorias(pd.Series(['Yes', 'No', "I'm not sure", None]), positivas=['Yes'])
    assert lista(ameaca) == [1.0, 0.0, 0.0, None]

def test_faixa_experiencia():
    anos = pd.Series([0.5, 4, 5, 9, 10, 19, 20, 51, np.nan])
    assert lista(classificar_faixa_experiencia(anos)) == ['0-4 anos', '0-4 anos', '5-9 anos', '5-9 anos', '10-19 anos',
                                                         '10-19 anos', '20+ anos', '20+ anos', None]

def test_perfil():
    s = pd.Series(['I am learning to code', 'I am a developer by profession', 'I code primarily as a hobby'])
    assert lista(classificar_perfil(s)) == ['Aprendendo', 'Profissional', None]

def test_faixa_satisfacao():
    assert lista(classificar_faixa_satisfacao(pd.Series([0, 5, 6, 7, 8, 10, np.nan]))) == \
        ['Baixa (0-5)', 'Baixa (0-5)', 'Média (6-7)', 'Média (6-7)', 'Alta (8-10)', 'Alta (8-10)', None]

def test_marcar_opcoes_com_apostrofo_tipografico():
    df = pd.DataFrame({'AIFrustration': ['I\u2019ve become less confident in my own problem-solving;AI solutions that are almost right, but not quite',
                                         'AI solutions that are almost right, but not quite', 'Não informado']})
    assert lista(marcar_opcoes(df, ['AIFrustration'], ['less confident in my own problem-solving'])) == [1.0, 0.0, None]

def test_marcar_opcoes_em_duas_colunas():
    df = pd.DataFrame({'mostly': ['Writing code', 'Não informado', 'Não informado', 'Testing code'],
                       'partially': ['Não informado', 'Learning new concepts or technologies', 'Não informado', 'Não informado']})
    trechos = ['Learning new concepts or technologies', 'Learning about a codebase']
    assert lista(marcar_opcoes(df, ['mostly', 'partially'], trechos)) == [0.0, 1.0, None, 0.0]

def test_forma_uso():
    aprender = pd.Series([1.0, 0.0, 0.0, np.nan])
    codigo = pd.Series([1.0, 1.0, 0.0, np.nan])
    assert lista(classificar_forma_uso(aprender, codigo)) == ['Aprende com IA', 'Só gera código', None, None]
