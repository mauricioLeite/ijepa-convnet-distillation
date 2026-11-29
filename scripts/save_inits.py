"""Salva as inicializações pareadas dos estudantes e o arquivo SHA256SUMS.

Nunca sobrescreve. Sem SHA256SUMS no destino: gera tudo; se algum .pt já existe, não escreve
nada e sai com código 3. Com SHA256SUMS (p.ex. num clone, onde os .pt não são versionados):
gera os .pt ausentes num diretório temporário, confere cada um contra o SHA256SUMS e só então
copia os que faltam; hash divergente é erro (código 1) e nada é copiado. Tudo presente e
conferido: código 3.
"""
import argparse
import hashlib
import io
import sys
import tempfile
from pathlib import Path

import torch

import models.student as student
from protocol import SEEDS, SIZES
from provenance import sha256_file, tracked, write_new


def _init_bytes(size: str, seed: int) -> tuple[bytes, int]:
    model = student.build_initialized_student(size, seed)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue(), student.count_parameters(model)


def _read_sums(path: Path, expected_names: list[str]) -> dict[str, str]:
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise SystemExit(f"erro: linha inválida em {path}: {line!r}")
        sums[parts[1].lstrip("*")] = parts[0]
    if sorted(sums) != sorted(expected_names):
        raise SystemExit(f"erro: {path} lista {sorted(sums)}; esperado {sorted(expected_names)}")
    return sums


def _refuse(existing: list[Path]) -> None:
    print(f"já existe, nada feito: {', '.join(map(str, existing))}")
    print("para regenerar tudo, mova os existentes antes:")
    print(f"  python -c \"from provenance import supersede; {'; '.join(f'supersede({str(p)!r})' for p in existing)}\"")
    raise SystemExit(3)


def _restore_from_sums(out_dir: Path, pairs: list, pt_names: list[str], rec: dict) -> None:
    """Confere os .pt presentes, gera os ausentes num temporário e só copia se todos baterem."""
    sums_path = out_dir / "SHA256SUMS"
    sums = _read_sums(sums_path, pt_names)
    present = [n for n in pt_names if (out_dir / n).exists()]
    bad = [n for n in present if sha256_file(out_dir / n) != sums[n]]
    if bad:
        raise SystemExit(f"erro: hash divergente de {sums_path} em {', '.join(str(out_dir / n) for n in bad)}; "
                         "nada feito")
    missing = [(pair, n) for pair, n in zip(pairs, pt_names) if n not in present]
    if not missing:
        print(f"conferido contra {sums_path}")
        _refuse([out_dir / n for n in pt_names] + [sums_path])

    with tempfile.TemporaryDirectory(prefix="save_inits_") as tmp:
        tmp = Path(tmp)
        for (size, seed), name in missing:
            data, _ = _init_bytes(size, seed)
            (tmp / name).write_bytes(data)
        bad = [n for _, n in missing if sha256_file(tmp / n) != sums[n]]
        if bad:
            raise SystemExit(f"erro: inits gerados divergem de {sums_path} em {', '.join(bad)} "
                             "(ambiente diferente?); nada copiado")
        for _, name in missing:
            rec["outputs"].append(str(write_new(out_dir / name, (tmp / name).read_bytes())))
    print(f"restaurados e conferidos contra {sums_path}: {', '.join(n for _, n in missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=student.INITS_DIR)
    args = parser.parse_args()

    with tracked("save_inits", sys.argv[1:]) as rec:
        pairs = [(size, seed) for size in SIZES for seed in SEEDS[size]]
        pt_names = [f"init_{size}_{seed}.pt" for size, seed in pairs]
        if (args.out_dir / "SHA256SUMS").exists():
            _restore_from_sums(args.out_dir, pairs, pt_names, rec)
            return
        existing = [args.out_dir / name for name in pt_names if (args.out_dir / name).exists()]
        if existing:
            _refuse(existing)

        sums = []
        for (size, seed), name in zip(pairs, pt_names):
            data, n_params = _init_bytes(size, seed)
            rec["outputs"].append(str(write_new(args.out_dir / name, data)))
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            if seed == SEEDS[size][0]:
                print(f"{size}: {n_params:,} parâmetros")
        rec["outputs"].append(str(write_new(args.out_dir / "SHA256SUMS", "".join(sums))))


if __name__ == "__main__":
    main()
