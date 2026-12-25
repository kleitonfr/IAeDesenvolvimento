import json
import pandas as pd
from pathlib import Path

PAINEL = Path('dados_painel')

def ler(nome):
    return pd.read_csv(PAINEL / f'{nome}.csv', encoding='utf-8')

def test_respondentes_por_ano():
    t = ler('geral_respondentes_por_ano').set_index(['recorte', 'ano'])['n_respondentes']
    assert t[('Global', 2023)] == 89184 and t[('Global', 2024)] == 65437 and t[('Global', 2025)] == 49191
    assert t[('Brasil', 2023)] == 2042 and t[('Brasil', 2024)] == 1375 and t[('Brasil', 2025)] == 825

def test_ausentes_aiselect_2025():
    t = ler('aed_ausentes')
    linha = t[(t.coluna == 'AISelect') & (t.ano == 2025)].iloc[0]
    assert linha.pct_nao_informado == 31.5

def test_coerencia_idade_registrada():
    t = ler('aed_coerencia_idade').set_index('ano')['removidos']
    assert t.to_dict() == {2023: 25, 2024: 18, 2025: 54}

def test_notebook_salvo_com_saidas():
    nb = json.loads(Path('AnaliseExploratoria.ipynb').read_text(encoding='utf-8'))
    com_saida = [c for c in nb['cells'] if c['cell_type'] == 'code' and c.get('outputs')]
    assert len(com_saida) >= 10

def test_h4_valores_conhecidos():
    t = ler('h4_uso_confianca_por_ano')
    g = t[t.recorte == 'Global'].set_index(['indicador', 'ano'])
    assert [g.loc[('Usa IA', a), 'percentual'] for a in (2023, 2024, 2025)] == [44.4, 61.8, 78.5]
    assert [g.loc[('Usa IA', a), 'n_grupo'] for a in (2023, 2024, 2025)] == [87973, 60907, 33720]
    assert [g.loc[('Confia na IA', a), 'percentual'] for a in (2023, 2024, 2025)] == [42.2, 43.0, 32.8]

def test_h1_so_2025_e_dois_grupos():
    t = ler('h1_frustracoes_por_forma_uso')
    assert set(t.ano) == {2025}
    assert set(t.forma_uso) == {'Aprende com IA', 'Só gera código'}
    assert 'Perdeu confiança' in set(t.indicador)
    assert t.percentual.between(0, 100).all()

def test_h2_faixas_e_anos():
    t = ler('h2_confianca_por_experiencia')
    assert set(t.ano) == {2023, 2024, 2025}
    assert set(t.faixa_experiencia) == {'0-4 anos', '5-9 anos', '10-19 anos', '20+ anos'}

def test_h3_anos_e_perfis():
    t = ler('h3_ameaca_por_perfil')
    assert set(t.ano) == {2024, 2025} and set(t.perfil) == {'Aprendendo', 'Profissional'}

def test_trends():
    assert ler('trends_anual').semanas.sum() == 259
    e = ler('trends_estados')
    assert len(e) == 27 and e.codigo_iso.str.startswith('BR-').all() and e.codigo_iso.is_unique

def test_h7_base_de_2025():
    t = ler('h7_uso_diario_por_satisfacao')
    assert set(t.ano) == {2025}
    assert t[t.recorte == 'Global'].n_grupo.sum() == 24918

def test_h6_quartis():
    t = ler('h6_por_faixa_salarial')
    assert set(t.faixa_salarial) == {'Q1', 'Q2', 'Q3', 'Q4'}
    assert set(t[t.indicador == 'Vê ameaça'].ano) == {2024, 2025}

def test_h5_compara_brasil_e_global():
    t = ler('h5_brasil_global')
    assert {'percentual_global', 'percentual_brasil', 'diferenca_pp', 'n_brasil'} <= set(t.columns)
    assert {'H1', 'H2', 'H3', 'H4', 'H6', 'H7'} <= set(t.hipotese)

def test_correlacao_no_intervalo():
    t = ler('correlacao_spearman')
    assert t.rho.between(-1, 1).all() and (t.n > 0).all()

def test_resumo_tem_as_sete_hipoteses():
    t = ler('resumo_hipoteses')
    assert list(t.hipotese) == ['H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7']
    assert set(t.resultado) <= {'Sustentada', 'Parcialmente sustentada', 'Não sustentada'}
    assert set(t.forca_relacao) <= {'desprezível', 'fraca', 'moderada', 'forte', 'não se aplica'}

def test_registro_de_decisoes():
    t = ler('registro_decisoes')
    assert list(t.columns) == ['decisao', 'motivo', 'efeito', 'onde'] and len(t) >= 15
