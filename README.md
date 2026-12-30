# A IA melhora os resultados, mas desenvolve quem programa?

Projeto final do curso de Analista de Dados (EBAC/Semantix), por Kleiton Ferreira.

A IA generativa já faz parte da rotina de quem programa. Este projeto usa dados públicos para investigar uma pergunta: **o uso da IA melhora os resultados, mas desenvolve o profissional e a forma como ele se percebe?**

## Painel e documentos

| Material | O que traz |
|---|---|
| [Painel no Looker Studio](https://datastudio.google.com/reporting/9dc6e51d-3300-4b44-a75d-3733a5cdf1b9) | Visualização interativa dos resultados |
| [Dissertação e levantamento](https://docs.google.com/document/d/1u8RIeOzl8uOIgvi_24lvc9dwQ7u6sYrUt88ERwEcEAA/edit?usp=sharing) | Problema, hipóteses, fontes de dados e metodologia |
| [Relatório de Insights](https://docs.google.com/document/d/1lpZ66gLs9kkuRyyWqv6Xuz_putbfIrJNpIIjDHnSQwk/edit?usp=drive_link) | Resultados, limitações e sugestões de ações |
| [Diário de bordo](https://docs.google.com/document/d/1JQBAwjRefOGFaIzemT90zSn8nfoOq1SnhKc6m2h07Jo/edit?usp=sharing) | Passo a passo das decisões durante o projeto |
| [Ponto de partida]([https://lnkd.in/p/d2RhpXcP](https://www.linkedin.com/pulse/se-ia-escreve-o-c%C3%B3digo-ent%C3%A3o-que-significa-programar-kleiton-ferreira-zxuzf)) | Eu ainda não sabia, mas foi aqui que comecei esse projeto |

## Principais achados

- **Mais uso, menos confiança:** de 2023 a 2025, o uso de IA passou de 44,4% para 78,5%, enquanto a confiança de quem usa caiu de 48,2% para 39,3%.
- **A experiência separa os grupos:** em 2025, 52,7% de quem programa há até 4 anos confia na IA, contra 35,5% de quem programa há 20 anos ou mais.
- **Iniciantes perdem mais confiança em si:** entre quem usa IA para aprender ou gerar código, 41,6% dos que programam há até 4 anos se dizem menos confiantes na própria capacidade de resolver problemas, contra 12,8% dos que programam há 20 anos ou mais.
- **Usar a IA para aprender não aparece como proteção:** quem aprende com ela relata essa perda um pouco mais (25,6%) do que quem só gera código (19,7%).
- **O Brasil usa mais e confia mais:** em 2025, 85,9% dos brasileiros usam IA e 42,7% dos que usam confiam nela, contra 78,5% e 39,3% na amostra global.

Os dados mostram relações, e não causas. As respostas são declaradas, e a amostra é voluntária.

![Uso, confiança e sentimento em relação à IA, de 2023 a 2025](graficos/h4_uso_confianca_por_ano.png)

## Hipóteses

| | Hipótese | Resultado |
|---|---|---|
| H1 | Quem usa IA também para aprender relata menos perda de confiança em si do que quem só gera código | Não sustentada |
| H2 | Quanto mais anos de experiência, menor a confiança na IA | Sustentada |
| H3 | Quem está aprendendo percebe a IA como ameaça com mais frequência do que os profissionais | Parcialmente sustentada |
| H4 | De 2023 a 2025, o uso de IA cresceu enquanto a confiança diminuiu | Sustentada |
| H5 | Os brasileiros seguem o mesmo padrão da amostra global | Parcialmente sustentada |
| H6 | A confiança na IA e a percepção de ameaça variam conforme o salário | Não sustentada |
| H7 | Quem está menos satisfeito no trabalho usa IA com mais intensidade | Não sustentada |

## Fontes de dados

| Fonte | Conteúdo | Período |
|---|---|---|
| [Stack Overflow Developer Survey](https://github.com/StackExchange/Survey) (licença ODbL) | Microdados anônimos, uma linha por respondente | 2023 a 2025 |
| [Google Trends](https://trends.google.com/trends/) | Interesse de busca por "ChatGPT" no Brasil, por semana e por estado | 26/12/2021 a 13/12/2026 |

A edição de 2026 da pesquisa ficou de fora porque mudou as perguntas e as escalas sobre IA, o que impede a comparação com os anos anteriores. O Google Trends entra só como contexto: busca não é uso.

## Estrutura do repositório

```
├── dados_brutos/        CSVs do Google Trends (os do Stack Overflow não são versionados)
├── dados_tratados/      Bases limpas em parquet
├── dados_painel/        Tabelas em CSV que alimentam o Looker Studio
├── graficos/            Gráficos gerados pela análise
├── tests/               Testes automatizados
├── LimpezaDadosStackOverflow.py
├── LimpezaDadosGoogleTrends.py
├── AnaliseExploratoria.ipynb      Análise exploratória (notebook)
├── AnaliseExploratoria.py         Mesmo conteúdo em formato de script
├── FuncoesAnalise.py              Funções usadas na análise
└── GuiaAnaliseDescritivaStackOverflow.md
```

## Como executar

O projeto foi desenvolvido com Python 3.11.

```bash
git clone https://github.com/kleitonfr/projeto_EBAC.git
cd projeto_EBAC

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux e macOS

pip install -r requirements.txt
```

Abra o `AnaliseExploratoria.ipynb` e execute as células em ordem. Ele lê as bases de `dados_tratados/` e gera novamente os arquivos de `dados_painel/` e `graficos/`.

Para rodar os testes:

```bash
pytest
```

**Sobre a limpeza:** não é preciso refazê-la para rodar a análise, porque as bases tratadas já estão no repositório. O `LimpezaDadosStackOverflow.py` parte de um CSV que reúne as três edições só com as colunas usadas no estudo. Esse arquivo fica fora do repositório por causa do tamanho; o Diário de bordo conta como ele foi montado.

## Ferramentas

Python (pandas, NumPy, SciPy, Matplotlib, seaborn), SQL (DuckDB), Jupyter, pytest, Google Planilhas e Looker Studio.
