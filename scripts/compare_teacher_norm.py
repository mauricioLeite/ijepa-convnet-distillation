"""Compara as duas normalizações de entrada do professor (imagenet e half) por diagnósticos.

Extrai (ou valida, se já em cache) as features do professor em train e val para cada
normalização e imprime uma tabela markdown com k-NN em val, desvio por dimensão, NMI e ARI.
Não escreve em docs/: a decisão está no README (seção "Estado atual", P1) e a tabela é só para conferência.
"""
import argparse
import sys

from evaluation.diagnostics import representation_diagnostics
from evaluation.extract import extract_splits
from evaluation.features import encoder_id, expected_identity, features_dir, load_features
from protocol import NUM_WORKERS
from provenance import tracked

NORMS = ("imagenet", "half")
COLUMNS = ("knn", "dim_std", "nmi", "ari")


def diagnose_norm(norm, num_workers):
    """Extrai/valida as features do professor com `norm`; devolve (status de extract_splits, diagnósticos treino -> val)."""
    status = extract_splits("teacher", ["train", "val"], teacher_norm=norm, num_workers=num_workers)
    enc_id = encoder_id("teacher", teacher_norm=norm)
    expected = expected_identity("teacher", teacher_norm=norm)
    x_fit, y_fit, _ = load_features(enc_id, "train", expected)
    x_query, y_query, _ = load_features(enc_id, "val", expected)
    return status, representation_diagnostics(x_fit, y_fit, x_query, y_query)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers não pode ser negativo")

    with tracked("compare_teacher_norm", sys.argv[1:]) as rec:
        rows = {}
        for norm in NORMS:
            out = features_dir(encoder_id("teacher", teacher_norm=norm))
            try:
                status, rows[norm] = diagnose_norm(norm, args.num_workers)
            except ValueError as exc:
                if out.is_dir():  # cache existente que não confere com os arquivos atuais
                    print(f"se o cache em {out} está desatualizado, mova-o antes de extrair de novo:")
                    print(f"  python -c \"from provenance import supersede; supersede({str(out)!r})\"")
                raise SystemExit(f"erro: {exc}")  # código 1; `tracked` guarda a causa no log
            for split, state in status.items():
                if state == "written":
                    rec["outputs"] += [str(out / f"{split}.npz"), str(out / f"{split}.json")]
        print("| norm | " + " | ".join(COLUMNS) + " |")
        print("|---|" + "---:|" * len(COLUMNS))
        for norm, scores in rows.items():
            print(f"| {norm} | " + " | ".join(f"{scores[c]:.4f}" for c in COLUMNS) + " |")


if __name__ == "__main__":
    main()
