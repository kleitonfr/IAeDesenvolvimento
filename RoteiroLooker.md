## Roteiro do painel no Looker Studio

Cada CSV de `dados_painel/` vira uma aba na planilha "Painel – IA e desenvolvedores", no Google Planilhas. No Looker Studio, cada aba é uma fonte de dados. As tabelas já trazem o percentual calculado na base certa, então os gráficos só precisam somar ou mostrar a coluna `percentual`, sem campos calculados. Nas tabelas com a coluna `recorte`, um controle de filtro Global/Brasil vale para a página toda.

| Página | Aba (fonte de dados) | Gráfico sugerido | Filtros |
|---|---|---|---|
| 1. Abertura: pergunta e amostra | `geral_respondentes_por_ano` | Barras por ano e cartões com o n | `recorte` |
| 2. Tendência (H4) e Brasil no Google | `h4_uso_confianca_por_ano` | Linhas por ano, uma por indicador | `recorte` |
| | `trends_semanal` | Série temporal (`semana` como data) | — |
| | `trends_anual` | Barras por ano | — |
| | `trends_estados` | Mapa geográfico (`codigo_iso` como subdivisão de país) | — |
| 3. Desenvolvimento e carreira (H1 e H3) | `h1_frustracoes_por_forma_uso` | Barras agrupadas: indicador × forma de uso | `recorte` |
| | `h3_ameaca_por_perfil` | Barras agrupadas: perfil × ano | `recorte`, `indicador` |
| 4. Quem confia (H2 e H6) | `h2_confianca_por_experiencia` | Linhas: faixa de experiência × ano | `recorte` |
| | `h6_por_faixa_salarial` | Barras: quartil × ano | `recorte`, `indicador` |
| 5. Satisfação e uso (H7) | `h7_uso_diario_por_satisfacao` | Barras por faixa de satisfação | `recorte` |
| | `h7_satisfacao_por_intensidade` | Tabela com média e mediana | `recorte` |
| 6. Brasil × Global (H5) | `h5_brasil_global` | Tabela com mapa de calor em `diferenca_pp` | `hipotese` |
| 7. Achados e ações | `resumo_hipoteses` | Tabela: hipótese, resultado, achado | — |
| Apêndice: qualidade dos dados | `aed_ausentes`, `correlacao_spearman`, `registro_decisoes` | Tabelas | `ano` |

**Cuidados no painel**

- Mostrar o `n_grupo` junto do percentual (por exemplo, como dica de ferramenta) e esconder ou marcar as linhas com `amostra_pequena`.
- Nas frustrações da H1, não usar barras empilhadas em 100%: uma pessoa pode marcar várias frustrações.
- Usar a agregação "Média" ou "Máximo" na coluna `percentual`, nunca "Soma", quando o gráfico juntar linhas.
- O Trends é contexto: deixar escrito na página que busca não é uso.