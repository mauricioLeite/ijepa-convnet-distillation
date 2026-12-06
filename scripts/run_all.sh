#!/usr/bin/env bash
# Run one campaign stage at a time and one command at a time on a single GPU. Leave existing outputs intact.
#
#   bash scripts/run_all.sh --stage u50|u100 --lr LR --epochs E [--dry-run]
#   bash scripts/run_all.sh --stage extract|probes|diagnose [--campaign CSV] [--dry-run]
#   (probes accepts --svm-params JSON, which defaults to artifacts/svm_params.json)
#
# Run from the repository root in the container. Command exit codes:
# 0: success. 3: already exists, skip and continue. Other codes stop the stage and propagate.
# Without --dry-run, also write output to ${MO433_RESULTS_DIR:-results}/run_all_<stamp>.log.
set -euo pipefail
export PYTHONUNBUFFERED=1   # Write messages to the log immediately, even if the process is killed later.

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
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

case "$stage" in
    u50|u100)
        [ -n "$lr" ] && [ -n "$epochs" ] || { echo "error: --stage $stage requires --lr and --epochs" >&2; exit 2; } ;;
    extract|probes|diagnose) ;;
    *) echo "error: --stage must be u50, u100, extract, probes, or diagnose" >&2; usage ;;
esac

results_dir="${MO433_RESULTS_DIR:-results}"
if [ "$dry_run" -eq 0 ]; then
    mkdir -p "$results_dir"
    exec 9> "$results_dir/run_all.lock"   # Hold the single-GPU lock through this process and its children.
    flock -n 9 || { echo "error: another run_all is in progress (lock at $results_dir/run_all.lock)" >&2; exit 1; }
    log="$results_dir/run_all_$(date -u +%Y%m%dT%H%M%SZ).log"
    [ ! -e "$log" ] || { echo "error: $log already exists" >&2; exit 1; }
    exec > >(tee -a "$log") 2>&1
    echo "log: $log"
fi

skipped=0
run() {  # Print the command, run it, and handle its exit code.
    echo "$*"
    [ "$dry_run" -eq 0 ] || return 0
    local rc=0
    "$@" </dev/null || rc=$?
    if [ "$rc" -eq 3 ]; then
        echo "skipped (already exists)"
        skipped=$((skipped + 1))
    elif [ "$rc" -ne 0 ]; then
        echo "error: '$*' exited with code $rc; stage '$stage' interrupted." >&2
        case "$stage" in
            u50|u100)
                echo "If the run is incomplete, rerun the same training command. train.py prints" >&2
                echo "'python scripts/resume.py <run_dir>'. Run directories are under $results_dir/runs/." >&2 ;;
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
    [ -f "$campaign" ] || { echo "error: manifest $campaign does not exist" >&2; exit 1; }
    header="$(head -n 1 "$campaign")"
    case "$header" in
        encoder_id,kind,size,seed,unlabeled_frac) ;;
        *) echo "error: unexpected header in $campaign: '$header' (expected: encoder_id,kind,size,seed,unlabeled_frac)" >&2; exit 1 ;;
    esac
    # Validate encoder_id, kind, and seed (empty or integer) before building any commands.
    while IFS=, read -r encoder_id kind size seed unlabeled_frac || [ -n "$encoder_id" ]; do
        [ -n "$encoder_id" ] || { echo "error: row without encoder_id in $campaign" >&2; exit 1; }
        case "$kind" in
            random|teacher|vicreg|distill) ;;
            *) echo "error: invalid kind '$kind' for $encoder_id (random, teacher, vicreg, or distill)" >&2; exit 1 ;;
        esac
        [[ "$seed" =~ ^[0-9]*$ ]] || { echo "error: seed '$seed' for $encoder_id is not an integer" >&2; exit 1; }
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

[ "$dry_run" -eq 1 ] || echo "stage '$stage' completed (skipped: $skipped)"
