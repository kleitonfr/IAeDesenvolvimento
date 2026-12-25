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
