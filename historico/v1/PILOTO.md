# Rodada 0 • EuroSAT RGB

ResNet-18 sem cabeça auxiliar ativa, semente 42, três épocas e duas permutações por escala. Piloto local em RTX 4060 Laptop. Foram usados 1.000 exemplos de treino e 200 de validação, 20 de cada classe na validação. A partição de teste permaneceu reservada. A seleção dos exemplos do piloto segue a ordem dos arquivos dentro das partições. A amostra é pequena e pode não representar toda a base.

| Condição | F1 macro médio | Diferença para a original |
|---|---:|---:|
| Original | 25,70% | — |
| Blocos 32 × 32 | 27,25% | +1,55 p.p. |
| Blocos 16 × 16 | 29,15% | +3,45 p.p. |
| Blocos 8 × 8 | 34,05% | +8,35 p.p. |
| Blocos 4 × 4 | 41,19% | +15,49 p.p. |
| Pixels | 32,18% | +6,48 p.p. |

A tabela usa intervenção menos original. No CSV a coluna drop_pp usa a convenção oposta, queda = original menos intervenção. Os 33 resultados, incluindo controles, foram recalculados pelas predições salvas. Os índices conferem com a validação.

**Por que investigar mais?** Nas imagens intactas, a rede previu SeaLake em 99 dos 200 casos, embora houvesse só 20 exemplos dessa classe. Nos dois embaralhamentos 4 × 4, previu 62 e 63. O deslocamento cíclico de blocos 4 × 4 deu F1 médio de 26,13%. Com uma grade neutra cobrindo junções em ambas as condições, o F1 passa de 15,93% para 12,77%. Nesse tamanho a própria grade oculta cerca de 41% da imagem. Esses resultados não isolam a causa da diferença.

**Próxima rodada.** Treino completo da ResNet pura, com atenção e com HRM, com e sem supervisão auxiliar. Conferir curvas de treino limpo e validação, distribuições de classes previstas, estabilidade entre sementes e intervenção pareada. Manter a escala primária 8 × 8. Não selecionar a escala mais extrema do piloto como hipótese confirmatória.

Arquivos em piloto/ incluem métricas, configuração, índices, predições e histórico, sem os pesos. A demonstração interativa pode ser recriada com python demo.py rgbdata EuroSAT_Interativo.html.
