#!/usr/bin/env bash
# Campanha: roda uma etapa por vez, um comando por vez (uma GPU), sem sobrescrever nada.
#
#   bash scripts/run_all.sh --stage u50|u100 --lr LR --epochs E [--dry-run]
#   bash scripts/run_all.sh --stage extract|probes|diagnose [--campaign CSV] [--dry-run]
#   (probes aceita --svm-params JSON; default artifacts/svm_params.json)
#
# Rode a partir de code/ (dentro do contêiner). Código de saída dos comandos:
# 0 ok; 3 já existe (pula e segue); outro valor para a etapa com esse código.
# Sem --dry-run, a saída também vai para ${MO433_RESULTS_DIR:-results}/run_all_<stamp>.log.
set -euo pipefail
export PYTHONUNBUFFERED=1   # as mensagens chegam ao log mesmo se o processo for morto

usage() {
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

stage="" lr="" epochs="" dry_run=0 campaign="artifacts/campaign.csv" svm_params="artifacts/svm_params.json"
while [ $# -gt 0 ]; do
    case "$1" in
        --stage)    [ $# -ge 2 ] || usage; stage="$2"; shift 2 ;;
        --lr)       [ $# -ge 2 ] || usage; lr="$2"; shift 2 ;;
        --epochs)   [ $# -ge 2 ] || usage; epochs="$2"; shift 2 ;;
        --campaign) [ $# -ge 2 ] || usage; campaign="$2"; shift 2 ;;
        --svm-params) [ $# -ge 2 ] || usage; svm_params="$2"; shift 2 ;;
        --dry-run)  dry_run=1; shift ;;
        -h|--help)  usage ;;
        *) echo "argumento desconhecido: $1" >&2; usage ;;
    esac
done

case "$stage" in
    u50|u100)
        [ -n "$lr" ] && [ -n "$epochs" ] || { echo "erro: --stage $stage exige --lr e --epochs" >&2; exit 2; } ;;
    extract|probes|diagnose) ;;
    *) echo "erro: --stage deve ser u50, u100, extract, probes ou diagnose" >&2; usage ;;
esac

results_dir="${MO433_RESULTS_DIR:-results}"
if [ "$dry_run" -eq 0 ]; then
    mkdir -p "$results_dir"
    exec 9> "$results_dir/run_all.lock"   # uma GPU: um run_all por vez (o lock vale até o fim, filhos incluídos)
    flock -n 9 || { echo "erro: outro run_all em execução (lock em $results_dir/run_all.lock)" >&2; exit 1; }
    log="$results_dir/run_all_$(date -u +%Y%m%dT%H%M%SZ).log"
    [ ! -e "$log" ] || { echo "erro: $log já existe" >&2; exit 1; }
    exec > >(tee -a "$log") 2>&1
    echo "log: $log"
fi

skipped=0
run() {  # ecoa o comando, executa e trata o código de saída
    echo "$*"
    [ "$dry_run" -eq 0 ] || return 0
    local rc=0
    "$@" </dev/null || rc=$?
    if [ "$rc" -eq 3 ]; then
        echo "pulado (já existe)"
        skipped=$((skipped + 1))
    elif [ "$rc" -ne 0 ]; then
        echo "erro: '$*' saiu com código $rc; etapa '$stage' interrompida." >&2
        case "$stage" in
            u50|u100)
                echo "Se o run ficou incompleto, rode de novo o mesmo comando de treino: train.py imprime" >&2
                echo "'python scripts/resume.py <run_dir>'. Os runs ficam em $results_dir/runs/." >&2
                echo "Num clone, os runs versionados não trazem final.pt/last.pt: não os retome; reproduza com" >&2
                echo "MO433_RESULTS_DIR e MO433_FEATURES_DIR numa raiz nova (p.ex. repro/results, repro/features)." >&2 ;;
        esac
        exit "$rc"
    fi
}

if [ "$stage" = u50 ] || [ "$stage" = u100 ]; then
    frac=1.0
    [ "$stage" = u50 ] && frac=0.5
    for method in vicreg distill; do
        for size_seeds in "small 0 1 2" "large 0 1"; do
            read -r size seeds <<< "$size_seeds"
            for seed in $seeds; do
                run python scripts/train.py --method "$method" --size "$size" --seed "$seed" \
                    --unlabeled-frac "$frac" --lr "$lr" --epochs "$epochs"
            done
        done
    done
else
    [ -f "$campaign" ] || { echo "erro: manifesto $campaign não existe" >&2; exit 1; }
    header="$(head -n 1 "$campaign")"
    case "$header" in
        encoder_id,kind,size,seed,unlabeled_frac) ;;
        *) echo "erro: cabeçalho inesperado em $campaign: '$header' (esperado: encoder_id,kind,size,seed,unlabeled_frac)" >&2; exit 1 ;;
    esac
    # validação antes de montar qualquer comando: encoder_id, kind e seed (vazio ou inteiro)
    while IFS=, read -r encoder_id kind size seed unlabeled_frac || [ -n "$encoder_id" ]; do
        [ -n "$encoder_id" ] || { echo "erro: linha sem encoder_id em $campaign" >&2; exit 1; }
        case "$kind" in
            random|teacher|vicreg|distill) ;;
            *) echo "erro: kind '$kind' de $encoder_id inválido (random, teacher, vicreg ou distill)" >&2; exit 1 ;;
        esac
        [[ "$seed" =~ ^[0-9]*$ ]] || { echo "erro: seed '$seed' de $encoder_id não é inteiro" >&2; exit 1; }
    done < <(tail -n +2 "$campaign")

    while IFS=, read -r encoder_id kind size seed unlabeled_frac || [ -n "$encoder_id" ]; do
        case "$stage" in
            extract)
                case "$kind" in
                    random)  run python scripts/extract.py --kind random --size "$size" --seed "$seed" --splits train val test ;;
                    teacher) run python scripts/extract.py --kind teacher --splits train val test ;;
                    vicreg|distill) run python scripts/extract.py --run "$results_dir/runs/$encoder_id" --splits train val test ;;  # encoder_id = run_id
                esac ;;
            probes)
                run python scripts/probe.py run --encoder-id "$encoder_id" --split test \
                    --svm-params "$svm_params" ;;
            diagnose)
                run python scripts/diagnose.py --encoder-id "$encoder_id" --split test ;;
        esac
    done < <(tail -n +2 "$campaign")
fi

[ "$dry_run" -eq 1 ] || echo "etapa '$stage' concluída (pulados: $skipped)"
