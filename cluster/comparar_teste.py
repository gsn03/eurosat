"""Compara teste e validação nas receitas de cluster/teste.csv. Só usa a biblioteca padrão."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

RAIZ = Path(__file__).resolve().parent.parent
ALVOS = (("Original", None), ("Desloc. 8", "shift-8"), ("Blocos 16", "shuffle-16"),
         ("Blocos 8", "shuffle-8"), ("Blocos 4", "shuffle-4"))
# Cada receita é comparada com a baseline que teve a mesma regularização.
SEM_FOLGA = "baseline G0"


def f1(metricas, condicao):
    if condicao is None:
        return 100 * metricas["original"]["f1_macro"]
    return 100 * mean(r["f1_macro"] for r in metricas["conditions"][condicao])


def main():
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "results/eurosat-apuana-resultados/runs"
    with (RAIZ / "cluster/teste.csv").open(encoding="utf-8") as arquivo:
        lista = list(csv.DictReader(arquivo))
    receitas, pendentes = {}, []
    for linha in lista:
        dados = {}
        for parte in ("val", "test"):
            caminho = runs / linha["run_id"] / f"{parte}-spatial/metrics.json"
            if caminho.is_file():
                dados[parte] = json.loads(caminho.read_text(encoding="utf-8"))
                if dados[parte]["split"] != parte or dados[parte]["sample_count"] != 4050:
                    sys.exit(f"Avaliação incompatível: {caminho}")
        if "test" not in dados:
            pendentes.append(linha["run_id"])
            continue
        if dados["test"]["checkpoint_epoch"] != dados["val"]["checkpoint_epoch"]:
            sys.exit(f"Épocas diferentes entre validação e teste: {linha['run_id']}")
        receitas.setdefault(linha["receita"], []).append(dados)
    print(f"{len(lista) - len(pendentes)} de {len(lista)} treinos com resultado de teste.")
    if pendentes:
        print("Faltam:", *pendentes[:5], "..." if len(pendentes) > 5 else "")
    completas = {nome: grupo for nome, grupo in receitas.items() if len(grupo) == 3}
    if not completas:
        print("Ainda não há receita com os três treinos testados.")
        return 1
    medias = {(nome, parte, alvo): mean(f1(d[parte], cond) for d in grupo)
              for nome, grupo in completas.items() for parte in ("val", "test") for alvo, cond in ALVOS}
    print("\nF1 macro no TESTE, média de três treinos. Entre parênteses, teste menos validação em p.p.\n")
    print(f"{'Receita':<46}" + "".join(f"{alvo:>17}" for alvo, _ in ALVOS))
    linhas = []
    for nome in completas:
        celulas = ""
        for alvo, _ in ALVOS:
            teste, val = medias[nome, "test", alvo], medias[nome, "val", alvo]
            celulas += f"{teste:>8.2f} ({teste - val:+.2f})".rjust(17)
            linhas.append({"receita": nome, "alvo": alvo, "f1_validacao": round(val, 4), "f1_teste": round(teste, 4),
                           "teste_menos_validacao_pp": round(teste - val, 4)})
        print(f"{nome:<46}{celulas}")
    if "baseline" in completas:
        print("\nGanho sobre a baseline no TESTE, em p.p. Entre parênteses, o ganho que apareceu na validação.\n")
        for nome in completas:
            base = SEM_FOLGA if nome.endswith(" G0") else "baseline"
            if nome == base or base not in completas:
                continue
            celulas = "".join(
                f"{medias[nome, 'test', a] - medias[base, 'test', a]:+8.2f} "
                f"({medias[nome, 'val', a] - medias[base, 'val', a]:+.2f})".rjust(17) for a, _ in ALVOS)
            print(f"{nome:<46}{celulas}")
    saida = RAIZ / "results/teste-vs-validacao.csv"
    with saida.open("w", newline="", encoding="utf-8-sig") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=linhas[0])
        escritor.writeheader()
        escritor.writerows(linhas)
    print(f"\nTabela salva em {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
