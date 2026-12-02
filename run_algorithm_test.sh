#!/usr/bin/env bash
# Populate the private leaderboard with the validation runner's 27 algorithms,
# dependency order, team names, and per-algorithm settings.
# --split test selects private tasks and data/clarifications_test.jsonl.
# One sample per task by default; --num-samples 3 tops up saved samples later.
# Artifacts stay under docs/data/private, separate from public validation runs.
# Publication is manual; this runner never changes docs/data/competition.json.
# Generation fills missing task/sample pairs; evaluation refreshes the collected results.
# Keep data and run settings fixed when reusing an output directory.
# Usage: ./run_algorithm_test.sh [--dry-run] [--num-samples N] [--clarification-model MODEL] [--output-dir DIR]
# Activate the project environment, or set PYTHON=/path/to/python.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
CLARIFICATION_MODEL="${CLARIFICATION_MODEL:-openai/gpt-6-luna}"
RUN_DIR="${PRIVATE_RUN_DIR:-docs/data/private}"
NUM_SAMPLES=1
dry_run=false
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --clarification-model|--output-dir|--num-samples)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "$1 requires a value" >&2
                exit 2
            fi
            if [[ "$1" == --clarification-model ]]; then
                CLARIFICATION_MODEL="$2"
            elif [[ "$1" == --output-dir ]]; then
                RUN_DIR="$2"
            else
                NUM_SAMPLES="$2"
            fi
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--dry-run] [--num-samples N] [--clarification-model MODEL] [--output-dir DIR]"
            echo "Defaults: one sample, 32 generation/evaluation workers (LAASeR: 16), GPT-6-luna clarifications."
            echo "Artifacts: docs/data/private/{generations,results}; relative paths use the repository root."
            echo "--num-samples is the total target; only missing generations make model calls."
            echo "Evaluation reruns tests on all saved generations and refreshes the private leaderboard."
            echo "Use a fresh output directory when changing models, data, or algorithm settings."
            echo "Publication is manual; docs/data/competition.json is left unchanged."
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ ! "$NUM_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
    echo "--num-samples must be a positive integer" >&2
    exit 2
fi
if ! "$dry_run"; then
    mkdir -p -- "$RUN_DIR/generations" "$RUN_DIR/results"
fi
run() {
    if "$dry_run"; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}
run_algorithm() {
    local name="$1" algorithm="$2" turns="$3" team="$4"
    shift 4
    local workers=32
    # LAASeR must stay at or below 16 workers to avoid exhausting host resources.
    if [[ "$name" == laaser_contract ]]; then workers=16; fi
    local generation_path="$RUN_DIR/generations/${name}_output.jsonl"
    local result_path="$RUN_DIR/results/${name}_results.jsonl"
    # Always invoke generation: its cache appends only missing task/sample pairs.
    run "$PYTHON" generate_responses.py "$algorithm" \
        --split test --output_path "$generation_path" --max_workers "$workers" \
        --max_clarification_turns "$turns" --num_samples "$NUM_SAMPLES" \
        --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL" "$@"
    run "$PYTHON" evaluate_responses.py --split test --max_workers "$workers" \
        --output_path "$result_path" --generation_path "$generation_path" --force_rerun \
        --submit "$team" --trusted
}

# Same precomputed order as run_algorithm_validation.sh; no runtime dependency audit.
run_algorithm baseline_direct clarify/baselines/direct.py 1 True
run_algorithm baseline_clarifygpt clarify/baselines/clarifygpt.py 1 True
run_algorithm baseline_okanagan clarify/baselines/okanagan.py 1 True
run_algorithm crosscheck_clarify clarify/algorithms/crosscheck_clarify.py 2 STIL-ETS
run_algorithm contrastive_clarifier clarify/algorithms/contrastive_clarifier.py 1 Dinh
run_algorithm contract_first clarify/algorithms/contract_first.py 1 D4vidHuang
run_algorithm infogain clarify/algorithms/infogain.py 1 RankOne
run_algorithm lip clarify/algorithms/lip.py 1 lip
run_algorithm assumption_driven_clarification clarify/algorithms/assumption_driven_clarification.py 1 SteveChen
run_algorithm witness_probe_v2 clarify/algorithms/witness_probe_v2.py 1 zhangchuangnankai
run_algorithm req_forge clarify/algorithms/req_forge.py 1 'Rubber Duckers'
run_algorithm structured_clarifier clarify/algorithms/structured_clarifier.py 1 BALabers
run_algorithm skywalker clarify/algorithms/skywalker.py 1 SkyWalker
run_algorithm wse_clarifier clarify/algorithms/wse_clarifier.py 2 WiSE
run_algorithm zarutskiy_clarifier clarify/algorithms/zarutskiy_clarifier.py 1 zarutskiysy
run_algorithm myteam_clarifier clarify/algorithms/myteam_clarifier.py 1 'Hitsz Hago'
run_algorithm decision_clarify clarify/algorithms/decision_clarify.py 1 'WEI Lab'
run_algorithm omega clarify/algorithms/omega.py 1 OmegaTeam
run_algorithm reqclarify clarify/algorithms/reqclarify.py 1 'NEXUS Lab' --temperature 0.0
run_algorithm softsec_adaptive clarify/algorithms/softsec_adaptive.py 10 SoftSec
run_algorithm shw_clarifier clarify/algorithms/shw_clarifier.py 3 SHW --decision_model openai/gpt-6-luna
run_algorithm clarifact clarify/algorithms/clarifact.py 1 KeepGoing-Z
run_algorithm laaser_contract clarify/algorithms/laaser_contract.py 1 'LAASeR - LIST'
run_algorithm lastx_clarification clarify/algorithms/lastx_clarification.py 1 LastX
run_algorithm qlarify clarify/algorithms/qlarify.py 1 TaG
run_algorithm flowchart_clarify clarify/algorithms/flowchart_clarify.py 1 Hougar
run_algorithm kloer clarify/algorithms/kloer.py 1 Kloer

