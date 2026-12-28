# EuroSAT | Classificação e organização espacial

Projeto de classificação das dez classes do EuroSAT RGB. O pipeline compara cenas originais com embaralhamento de blocos e deslocamento cíclico, aplicados antes do redimensionamento. A entrada de todos os comandos é `python -m eurosat`.

## Usar no VS Code

```powershell
$python = '.\.venv\Scripts\python.exe'
$dataset = "$env:USERPROFILE\Downloads\archive.zip"
& $python -m eurosat list-models
& $python -m eurosat train --data $dataset --matrix cluster/benchmark.csv --row 0 --device cuda
```

O ambiente `.venv` nesta máquina usa o PyTorch com CUDA disponível no projeto HRM. Para instalar em outra máquina, crie um ambiente virtual e instale as dependências de `requirements.txt`. Para GPU, use a distribuição de PyTorch compatível com o ambiente CUDA da máquina.

O manifesto `data/manifest.csv` já foi gerado a partir do ZIP encontrado em Downloads. A auditoria em `data/manifest.audit.json` registrou 27.000 cenas RGB únicas, 27.597 arquivos na pasta multiespectral e zero duplicatas RGB. A divisão estratificada tem 18.900 cenas de treino, 4.050 de validação e 4.050 de teste.

## Preparar os dados e a matriz em outro ambiente

```text
python -m eurosat prepare --data /caminho/EuroSAT.zip --manifest data/manifest.csv
python -m eurosat benchmark-matrix --output runs/benchmark.csv
```

`--data` também aceita a pasta extraída. A preparação confere classe, RGB de 64 × 64, legibilidade e duplicatas por pixels. `--previous-manifest` permite reaproveitar um CSV de `image_id` e `split` que cubra todos os IDs. Use o mesmo manifesto ao comparar modelos.

A matriz [cluster/benchmark.csv](cluster/benchmark.csv) tem cinco linhas de índice `0` a `4`. A ordem é ResNet-18, ResNet-18 + HRM-64, ConvNeXt-Tiny, ViT-Tiny e MetaFormer + HRM-64. Cada execução usa três épocas, o conjunto inteiro de treino e a validação completa.

## Treino oficial

As definições das arquiteturas, os blocos e os métodos `forward` do pipeline atual estão em [eurosat/models.py](eurosat/models.py). O arquivo agrupa as redes por família, e a função `build` seleciona a variante pelo nome da matriz. AlexNet, VGG-16, ResNet-50, DenseNet-121, Inception-v3, EfficientNet, Swin e MaxViT usam código adaptado do TorchVision 0.24.1 sob [licença BSD de três cláusulas](eurosat/LICENSE.torchvision).

O modo `--stage official` exige até 50 épocas e paciência de 15. O treino salva `best.pt` na primeira época que atinge o maior F1 macro de validação e `last.pt` para retomada com `--resume`. O histórico registra entropia cruzada e F1 macro no treino limpo e na validação. A perda de otimização fica em um campo próprio.

As variantes usam AdamW e agendamento cosseno por padrão. A opção `--supervision hierarchical` acrescenta uma cabeça auxiliar de quatro superclasses, com `--auxiliary-weight 0.3` como valor configurável. `--regime G0`, `G1`, `G2` e `G3` seleciona as combinações de dropout e label smoothing do plano. `list-models` mostra as 33 variantes implementadas e suas resoluções de entrada. A ViT-Tiny usa patches de 8 × 8. A Híbrida usa três recortes de 24 × 24 e uma configuração de ablação para cada seletor ou misturador descrito no plano.

`train --matrix ARQUIVO --row N` lê as configurações de uma linha do CSV. Use a matriz de benchmark como referência para as colunas. A v1 documenta as [96 execuções planejadas](historico/v1/matrix.csv) e o [controle de grade original](historico/v1/spatial.py), usado no cálculo de `grid_drop_pp`. Consulte as [matrizes executadas no Apuana](cluster/matrizes-executadas/) para recuperar os parâmetros das rodadas submetidas. A semente 42, duas repetições por escala e o peso auxiliar 0,3 são os padrões da implementação local.

## Avaliar e gerar resultados

```text
python -m eurosat evaluate --data /caminho/EuroSAT.zip --checkpoint runs/benchmark-resnet18-s42/best.pt --output runs/benchmark-resnet18-s42/val --split val --limit 200 --device cuda
python -m eurosat report --runs runs --output results/benchmark
```

`evaluate` salva métricas por condição e predições com probabilidades por imagem. A opção `--limit` serve para medir o custo da avaliação em uma amostra estratificada. Ao confirmar o protocolo, use `--split test` com o checkpoint selecionado e omita `--limit` para avaliar a partição inteira. As escalas são 32, 16, 8, 4 e 1 pixel. O relatório exporta tempo, VRAM, parâmetros, curvas por época, F1 e acurácia originais, queda de F1, queda de recall por classe e matrizes de confusão.

## Resultados de validação

Os CSVs consolidam 205 treinos. As métricas de avaliação são da partição de validação. O identificador `run_id` permite cruzar os resultados com as configurações das [matrizes executadas](cluster/matrizes-executadas/).

| Arquivo | Conteúdo |
| --- | --- |
| [resumo.csv](resultados/validacao/resumo.csv) | Resumo e melhor época por treino |
| [epocas.csv](resultados/validacao/epocas.csv) | Histórico por época |
| [metricas-originais.csv](resultados/validacao/metricas-originais.csv) | Métricas nas imagens originais |
| [sensibilidade-espacial.csv](resultados/validacao/sensibilidade-espacial.csv) | Métricas por operação e escala |

### Avaliação no conjunto de teste

A [matriz de teste](cluster/teste.csv) lista os checkpoints escolhidos na validação. No Windows, execute `rodar-teste.cmd` para enviar a avaliação ao Apuana. O script [submit-test.sh](cluster/submit-test.sh) usa os `best.pt` já treinados. Após o job terminar, `ver-teste.cmd` baixa as métricas e, quando há uma configuração completa, gera `results/teste-vs-validacao.csv`. O caminho do Python no cluster pode ser configurado por `EUROSAT_PYTHON`.

## Apuana

```bash
export EUROSAT_DATA=/caminho/EuroSAT.zip
export EUROSAT_MANIFEST="$PWD/data/manifest.csv"
export EUROSAT_MATRIX="$PWD/cluster/benchmark.csv"
export EUROSAT_PYTHON="$PWD/.venv/bin/python"
mkdir -p logs
sbatch --partition=short-simple --qos=simple --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=04:00:00 --array=0-4%2 --output=logs/%x_%A_%a.out cluster/train-array.sh
```

Cada tarefa do Slurm treina a linha atribuída e grava checkpoints e métricas no diretório do `run_id`. A verificação do protocolo pode ser executada com `python -m unittest discover -s tests`.

## Piloto e demonstração espacial

A pasta [historico/v1](historico/v1/) conserva o primeiro pipeline, a matriz de 96 configurações, o script Slurm e a [configuração usada no piloto](historico/v1/piloto/config.json). Os comandos de reprodução da v1 estão no [README daquela versão](historico/v1/README.md) e devem ser executados a partir de `historico/v1`.

Abra [EuroSAT_Interativo.html](historico/v1/EuroSAT_Interativo.html) em um navegador para comparar cenas originais, embaralhamento de blocos e deslocamento cíclico. O código de geração está em [demo.py](historico/v1/demo.py).
