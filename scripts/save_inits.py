"""Salva as inicializações pareadas dos estudantes e o arquivo SHA256SUMS.

Nunca sobrescreve: se qualquer destino já existe, não escreve nada e sai com código 3.
"""
import argparse
import hashlib
import io
import sys
from pathlib import Path

import torch

import models.student as student
from protocol import SEEDS, SIZES
from provenance import tracked, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=student.INITS_DIR)
    args = parser.parse_args()

    with tracked("save_inits", sys.argv[1:]) as rec:
        pairs = [(size, seed) for size in SIZES for seed in SEEDS[size]]
        names = [f"init_{size}_{seed}.pt" for size, seed in pairs] + ["SHA256SUMS"]
        existing = [args.out_dir / name for name in names if (args.out_dir / name).exists()]
        if existing:
            print(f"já existe, nada feito: {', '.join(map(str, existing))}")
            missing = [n for n in names if not (args.out_dir / n).exists()]
            if (args.out_dir / "SHA256SUMS").exists() and missing:
                print("faltam arquivos .pt (clone novo?); recrie fora do destino e confira o hash:")
                print(f"  python scripts/save_inits.py --out-dir /tmp/inits && cp -n /tmp/inits/init_*.pt {args.out_dir}/"
                      f" && (cd {args.out_dir} && sha256sum -c SHA256SUMS)")
            print("para regenerar tudo, mova os existentes antes:")
            print(f"  python -c \"from provenance import supersede; {'; '.join(f'supersede({str(p)!r})' for p in existing)}\"")
            raise SystemExit(3)

        sums = []
        for (size, seed), name in zip(pairs, names):
            model = student.build_initialized_student(size, seed)
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            data = buf.getvalue()
            rec["outputs"].append(str(write_new(args.out_dir / name, data)))
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            if seed == SEEDS[size][0]:
                print(f"{size}: {student.count_parameters(model):,} parâmetros")
        rec["outputs"].append(str(write_new(args.out_dir / "SHA256SUMS", "".join(sums))))


if __name__ == "__main__":
    main()
