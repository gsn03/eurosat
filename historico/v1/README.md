# EuroSAT • Quanto importa a organização espacial?

Objetivo primário — classificar dez tipos de cobertura e uso do solo em RGB 64 × 64. Pergunta experimental — qual a perda de F1 macro ao embaralhar os blocos de uma imagem mantendo os pixels RGB e o conteúdo interno de cada bloco?

Fonte selecionada no [Kaggle](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset). Referência original de Helber et al., [EuroSAT](https://github.com/phelber/EuroSAT). O pacote inclui o código, a matriz e resultados preliminares agregados. As imagens ficam fora dele.

## Protocolo

1. Remover duplicatas por hash dos pixels, interromper em conflito de classe e separar 70/15/15 por classe com semente 42. Foram lidas 27.000 imagens distintas, com 18.900 de treino e 4.050 em cada conjunto reservado. A separação por imagem não garante independência geográfica. Investigar uma divisão por região se houver coordenadas confiáveis antes de alegar generalização geográfica.
2. Treinar apenas com imagens intactas, reflexões e rotações de quadrante. Normalização fixa para [-1,1], AdamW, LR 0,001, warmup de três épocas, cosseno, weight decay 0,0001, dropout 0,25 e suavização 0,05 na tarefa principal. Teto proposto de 30 épocas, paciência 6 por F1 macro de validação. Usar entropia cruzada e monitorar a diferença de F1 entre treino limpo e validação.
3. Cabeça principal com dez logits e auxiliar de quatro. Perda = CE principal + λ × CE auxiliar. Comparar λ = 0 e 0,3 com a mesma inicialização e ordem dos exemplos. As superclasses são uma proposta do projeto, não rótulos adicionais oficiais. Agricultura reúne AnnualCrop, PermanentCrop e Pasture. Vegetação reúne Forest e HerbaceousVegetation. Infraestrutura reúne Highway, Industrial e Residential. Água reúne River e SeaLake. Apenas a cabeça principal determina a métrica e o checkpoint.
4. Aplicar na inferência a mesma permutação por índice da imagem, escala e repetição para todos os modelos e sementes. Medir blocos de 32, 16, 8, 4 e 1 pixel de lado. Uma permutação pode deixar alguns blocos fixos, mas a identidade completa é descartada. O rótulo usado é o da cena original. Com pixels individuais, a cena deixa de ser interpretável e o teste passa a medir o sinal residual de cor.
5. Controles — deslocamento cíclico rígido na mesma grade e comparação entre original e embaralhada com linhas neutras idênticas nas junções. A grade oculta parte dos pixels, sobretudo com blocos pequenos. Não se aplica à permutação individual. Os controles ajudam a identificar efeitos de posição e de borda sem eliminá-los por completo.
6. Contraste primário proposto para a rodada completa — queda de F1 macro com blocos 8 × 8, em pontos percentuais, comparando ResNet-18 + HRM-64 com ResNet-18 + atenção, ambas sem supervisão auxiliar. Comparar também cada F1 limpo. Avaliar a mudança da queda ao ativar a supervisão auxiliar. Uma queda menor por si só não significa classificação melhor. Se o F1 inicial for baixo, existe menos margem para queda.
7. Usar cinco permutações por escala, calcular F1 para cada repetição e depois tirar a média. Calcular recall por classe, em especial River e Highway em comparação com Forest e Pasture. Relatar por semente e agregar as diferenças pareadas. Repetições de permutação não equivalem a novas imagens. O resumo automático cobre cada treino individual. Inferência estatística entre sementes e bootstrap pareado permanecem para a análise final.

## Matriz independente do projeto de histopatologia

| Rodada | Objetivo | Treinos |
|---|---|---:|
| 1 | Nove arquiteturas sem tarefa auxiliar | 9 |
| 2 | Mesmas arquiteturas com tarefa auxiliar | 9 |
| 3 | Ablações adicionais com semente 42 | 6 |
| 4 | Repetir os 18 contrastes nas sementes 43 e 44 | 36 |
| 5 | Repetir nas sementes 45 e 46 | 36 |

As 96 execuções são planejadas. A família principal usa ResNet-18 adaptada, com mapa final 8 × 8. ConvNeXt-Tiny recebe o módulo após o segundo estágio. MetaFormer tem quatro blocos e 64 tokens. ViT usa patches de 8 × 8. O módulo HRM foi incorporado do projeto gsn03/HRM, sob licença MIT em hrm/LICENSE. A adaptação da híbrida DMRI exige projeto próprio porque o EuroSAT não possui uma região central anotada.

## Reprodução

Python 3.10 ou posterior. Configurar um ambiente com PyTorch compatível com a GPU. Executar na raiz do projeto. O download parcial depende do layout do ZIP do Kaggle. Como alternativa, passar o ZIP completo do Kaggle ou a pasta RGB diretamente para data.py. Usar um diretório novo para o cache.

```bash
python -m pip install -r requirements.txt
python download.py
python data.py rgb.zip rgbdata
python checks.py
python run.py rgbdata resnet_fine_s42 --pilot --epochs 3 --reps 2
python summary.py runs/pilot > piloto.csv
```

O piloto seleciona os primeiros 100 exemplos de treino e 20 de validação de cada classe na ordem do arquivo. É uma verificação funcional de escopo reduzido. Não utilizar para ranquear arquiteturas. A opção --out permite novos destinos. O código recusa sobrescrever execuções.

No Apuana, com o cache e o ambiente prontos, ajustar partição, QoS e tempo à disponibilidade. O array inicial executa seis configurações da ResNet com e sem supervisão auxiliar. O restante da matriz pode ser executado pelo ID da linha.

```bash
mkdir -p logs
export EURO_PYTHON="$PWD/.venv/bin/python"
export EURO_DATA="$PWD/rgbdata"
sbatch apuana.sh
python summary.py runs/full > validacao.csv
```

Cada treino grava pesos, histórico por época, configuração e resultados espaciais de validação. A pasta val contém as previsões por índice e os recalls por classe. No resumo, drop_pp positivo indica perda de F1. grid_drop_pp compara as duas condições com grade. Somente após congelar arquitetura e análise, usar --action test com o mesmo ID e cache para abrir o teste interno. O piloto recusa esse modo.
