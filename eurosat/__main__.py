"""Comandos do projeto, disponíveis com python -m eurosat."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from .config import REGIMES, SPATIAL_AUGMENTATIONS, SPATIAL_SCHEDULES, SPATIAL_TRAIN_SCALES, Run, read_matrix, write_benchmark
from .data import prepare


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("use um valor positivo")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("use um valor não negativo")
    return number


def data_arguments(parser):
    parser.add_argument("--data", required=True, type=Path, help="ZIP local ou pasta extraída do EuroSAT RGB")
    parser.add_argument("--manifest", default=Path("data/manifest.csv"), type=Path)


def device_arguments(parser):
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda ou cuda:N")
    parser.add_argument("--workers", default=0, type=nonnegative)
    parser.add_argument("--threads", type=positive, help="Número de threads intra-op do PyTorch")


def parser_for_cli():
    parser = argparse.ArgumentParser(description="EuroSAT RGB | Classificação e sensibilidade espacial")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("prepare", help="Auditar as imagens e gerar a divisão 70/15/15")
    data_arguments(audit)
    audit.add_argument("--split-seed", default=42, type=nonnegative)
    audit.add_argument("--allow-subset", action="store_true", help="Aceitar uma base reduzida para desenvolvimento")
    audit.add_argument("--previous-manifest", type=Path, help="CSV com image_id e split para reaproveitar a divisão")
    matrix = sub.add_parser("benchmark-matrix", help="Gerar as cinco linhas do benchmark de três épocas")
    matrix.add_argument("--output", type=Path, default=Path("runs/benchmark.csv"))
    matrix.add_argument("--batch-size", type=positive, default=32)
    matrix.add_argument("--seed", type=nonnegative, default=42)
    report = sub.add_parser("report", help="Exportar custos, curvas de treino e sensibilidade em CSV")
    report.add_argument("--runs", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    training = sub.add_parser("train", help="Treinar um modelo e salvar checkpoints pela validação original")
    data_arguments(training)
    device_arguments(training)
    training.add_argument("--output", type=Path, default=Path("runs"))
    training.add_argument("--run-id")
    training.add_argument("--model", default="resnet18", help="Use list-models para consultar as variantes")
    training.add_argument("--seed", type=nonnegative, default=42)
    training.add_argument("--supervision", choices=("fine", "hierarchical"), default="fine")
    training.add_argument("--regime", choices=tuple(REGIMES), default="G0")
    training.add_argument("--auxiliary-weight", type=float, default=0.3)
    training.add_argument("--epochs", type=positive, default=50)
    training.add_argument("--patience", type=positive, default=15)
    training.add_argument("--batch-size", type=positive, default=32)
    training.add_argument("--accumulation", type=positive, default=1)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--weight-decay", type=float, default=0.0001)
    training.add_argument("--spatial-augmentation", choices=SPATIAL_AUGMENTATIONS, default="none",
                          help="Perturbação espacial aplicada durante o treino")
    training.add_argument("--spatial-probability", type=float, default=0.5)
    training.add_argument("--spatial-scales", choices=SPATIAL_TRAIN_SCALES, default="8")
    training.add_argument("--spatial-schedule", choices=SPATIAL_SCHEDULES, default="constant")
    training.add_argument("--clean-samples", type=positive, default=1024)
    training.add_argument("--stage", choices=("development", "benchmark", "official"), default="development")
    training.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    training.add_argument("--matrix", type=Path)
    training.add_argument("--row", type=nonnegative, help="Índice da linha da matriz, a partir de 0")
    training.add_argument("--resume", action="store_true", help="Retomar a partir da última época concluída")
    training.add_argument("--train-limit", type=positive)
    training.add_argument("--val-limit", type=positive)
    evaluation = sub.add_parser("evaluate", help="Avaliar original, embaralhamento e deslocamento em cinco escalas")
    data_arguments(evaluation)
    device_arguments(evaluation)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--split", choices=("val", "test"), default="val")
    evaluation.add_argument("--repetitions", type=positive, default=2)
    evaluation.add_argument("--perturb-seed", type=nonnegative, default=2026)
    evaluation.add_argument("--batch-size", type=positive)
    evaluation.add_argument("--limit", type=positive, help="Amostra estratificada para estimar tempo de avaliação")
    sub.add_parser("list-models", help="Listar cada variante e sua resolução de entrada")
    return parser


def run_config(args):
    if args.matrix is not None or args.row is not None:
        if args.matrix is None or args.row is None or args.run_id is not None:
            raise ValueError("Use --matrix com --row ou configure a execução diretamente com --run-id.")
        return read_matrix(args.matrix, args.row)
    if not args.run_id:
        raise ValueError("Informe --run-id ou selecione uma linha com --matrix e --row.")
    return Run(**{name: getattr(args, name) for name in Run.__dataclass_fields__})


def main(argv=None):
    parser = parser_for_cli()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            audit = prepare(args.data, args.manifest, args.split_seed, allow_subset=args.allow_subset,
                            previous_manifest=args.previous_manifest)
            result = {"manifest": str(args.manifest), "audited_images": audit["valid_rgb_files"],
                      "duplicates": len(audit["duplicates"]),
                      "skipped_multispectral": audit["skipped_multispectral"],
                      "splits": {split: sum(counts.values()) for split, counts in audit["split_counts"].items()}}
        elif args.command == "benchmark-matrix":
            write_benchmark(args.output, batch_size=args.batch_size, seed=args.seed)
            result = {"matrix": str(args.output), "runs": 5}
        elif args.command == "report":
            from .report import export

            result = export(args.runs, args.output)
        elif args.command == "list-models":
            from .models import MODEL_NAMES, input_size

            result = {name: input_size(name) for name in MODEL_NAMES}
        else:
            import torch

            from .engine import evaluate, select_device, train

            if args.threads is not None:
                torch.set_num_threads(args.threads)
            device = select_device(args.device)
            if args.command == "train":
                result = train(args.data, args.manifest, args.output, run_config(args), device=device,
                               workers=args.workers, resume=args.resume, train_limit=args.train_limit,
                               val_limit=args.val_limit)
            else:
                evaluation = evaluate(args.data, args.manifest, args.checkpoint, args.output, split=args.split,
                                      repetitions=args.repetitions, perturb_seed=args.perturb_seed, device=device,
                                      workers=args.workers, batch_size=args.batch_size, limit=args.limit)
                result = {"output": str(args.output), "f1_macro": evaluation["original"]["f1_macro"],
                          "samples": evaluation["sample_count"], "seconds": evaluation["evaluation_seconds"]}
    except (ValueError, OSError, BadZipFile, FloatingPointError) as exc:
        parser.exit(2, f"Erro: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
