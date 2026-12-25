import numpy as np
import pandas as pd
from FuncoesAnalise import (filtrar_salario, classificar_faixa_salarial, testar_associacao, testar_spearman,
                            calcular_percentual, resumir_trends_anual, exportar_tabela, classificar_forca)

def test_filtrar_salario_remove_extremos_por_ano():
    valores = [500.0] + [1000.0 * i for i in range(1, 201)] + [10_000_000.0]
    s = pd.Series(valores); ano = pd.Series(['2023'] * len(valores))
    r = filtrar_salario(s, ano)
    assert pd.isna(r.iloc[0]) and pd.isna(r.iloc[-1])
    assert r.iloc[100] == 100_000.0

def test_faixa_salarial_dentro_do_pais_com_minimo():
    salario = pd.Series(list(range(1, 101)) + list(range(1, 100)) + [np.nan], dtype=float)
    pais = pd.Series(['A'] * 100 + ['B'] * 99 + ['A'])
    ano = pd.Series(['2023'] * 200)
    r = classificar_faixa_salarial(salario, pais, ano)
    assert r.iloc[:100].value_counts().to_dict() == {'Q1': 25, 'Q2': 25, 'Q3': 25, 'Q4': 25}
    assert r.iloc[0] == 'Q1' and r.iloc[99] == 'Q4'
    assert r.iloc[100:].isna().all()

def test_v_cramer_associacao_perfeita_e_nula():
    perfeita = pd.DataFrame({'g': ['a'] * 50 + ['b'] * 50, 'r': ['x'] * 50 + ['y'] * 50})
    assert round(testar_associacao(perfeita, 'g', 'r')['v_cramer'], 2) == 1.0
    nula = pd.DataFrame({'g': ['a', 'a', 'b', 'b'] * 25, 'r': ['x', 'y', 'x', 'y'] * 25})
    assert round(testar_associacao(nula, 'g', 'r')['v_cramer'], 2) == 0.0
    assert testar_associacao(nula, 'g', 'r')['n'] == 100

def test_spearman_conta_so_pares_completos():
    df = pd.DataFrame({'x': [1, 2, 3, 4, np.nan], 'y': [10, 20, 30, 40, 50]})
    r = testar_spearman(df, 'x', 'y')
    assert round(r['rho'], 6) == 1.0 and r['n'] == 4

def test_calcular_percentual_exclui_nulos_da_base(capsys):
    df = pd.DataFrame({'grupo': ['A'] * 4 + ['B'] * 50 + [None],
                       'confia': [1.0, 0.0, 1.0, np.nan] + [1.0] * 50 + [1.0]})
    t = calcular_percentual(df, ['grupo'], 'confia', mostrar_sql=True)
    assert t.to_dict('records') == [
        {'grupo': 'A', 'percentual': 66.7, 'n_grupo': 3, 'amostra_pequena': True},
        {'grupo': 'B', 'percentual': 100.0, 'n_grupo': 50, 'amostra_pequena': False}]
    assert 'SELECT' in capsys.readouterr().out

def test_trends_anual_ignora_semana_incompleta():
    df = pd.DataFrame({'semana': pd.to_datetime(['2025-01-05', '2025-01-12', '2025-01-19', '2025-01-26']),
                       'interesse_busca': [10.0, 20.0, 30.0, 90.0],
                       'semana_incompleta': [False, False, False, True]})
    assert resumir_trends_anual(df).to_dict('records') == [{'ano': 2025, 'interesse_medio': 20.0, 'semanas': 3}]

def test_exportar_tabela_preserva_acentos(tmp_path):
    t = pd.DataFrame({'grupo': ['Só gera código'], 'percentual': [12.5]})
    caminho = exportar_tabela(t, 'teste', pasta=str(tmp_path))
    assert pd.read_csv(caminho, encoding='utf-8').equals(t)

def test_classificar_forca_usa_a_regua_e_ignora_sinal():
    assert [classificar_forca(v) for v in (0.03, 0.1, -0.15, 0.3, 0.49, 0.5, -0.8)] == \
        ['desprezível', 'fraca', 'fraca', 'moderada', 'moderada', 'forte', 'forte']
