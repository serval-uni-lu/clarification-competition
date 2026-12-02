#!/usr/bin/env bash
# Evaluate 24 submissions and three baselines on the public validation split.
# Generate three samples per task and report their aggregate metrics.
# Results update docs/data/leaderboard.csv with organizer confirmation.
# Usage: ./run_algorithm_validation.sh [--dry-run] [--clarification-model MODEL]
# Activate the project environment, or set PYTHON=/path/to/python.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
CLARIFICATION_MODEL="${CLARIFICATION_MODEL:-openai/gpt-6-luna}"
dry_run=false
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=true; shift ;;
        --clarification-model)
            if (( $# < 2 )); then
                echo "--clarification-model requires a model name" >&2
                exit 2
            fi
            CLARIFICATION_MODEL="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--dry-run] [--clarification-model MODEL]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
run() {
    if "$dry_run"; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}
if ! "$dry_run"; then
    mkdir -p docs/data/raw
fi

# 01. baseline_direct
run "$PYTHON" generate_responses.py clarify/baselines/direct.py --split val --output_path baseline_direct_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/baseline_direct_results.jsonl --force_rerun --generation_path baseline_direct_output.jsonl --submit True --trusted

# 02. baseline_clarifygpt
run "$PYTHON" generate_responses.py clarify/baselines/clarifygpt.py --split val --output_path baseline_clarifygpt_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/baseline_clarifygpt_results.jsonl --force_rerun --generation_path baseline_clarifygpt_output.jsonl --submit True --trusted

# 03. baseline_okanagan
run "$PYTHON" generate_responses.py clarify/baselines/okanagan.py --split val --output_path baseline_okanagan_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/baseline_okanagan_results.jsonl --force_rerun --generation_path baseline_okanagan_output.jsonl --submit True --trusted

# 04. crosscheck_clarify
run "$PYTHON" generate_responses.py clarify/algorithms/crosscheck_clarify.py --split val --output_path crosscheck_clarify.jsonl --max_workers 32 --max_clarification_turns 2 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/crosscheck_clarify.jsonl --force_rerun --generation_path crosscheck_clarify.jsonl --submit STIL-ETS --trusted

# 05. contrastive_clarifier
run "$PYTHON" generate_responses.py clarify/algorithms/contrastive_clarifier.py --split val --output_path contrastive_clarifier_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/contrastive_clarifier_results.jsonl --force_rerun --generation_path contrastive_clarifier_output.jsonl --submit Dinh --trusted

# 06. contract_first
run "$PYTHON" generate_responses.py clarify/algorithms/contract_first.py --split val --output_path contract_first_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/contract_first_results.jsonl --force_rerun --generation_path contract_first_output.jsonl --submit D4vidHuang --trusted

# 07. infogain
run "$PYTHON" generate_responses.py clarify/algorithms/infogain.py --split val --output_path infogain_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/infogain_results.jsonl --force_rerun --generation_path infogain_output.jsonl --submit RankOne --trusted

# 08. lip
run "$PYTHON" generate_responses.py clarify/algorithms/lip.py --split val --output_path lip_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/lip_results.jsonl --force_rerun --generation_path lip_output.jsonl --submit lip --trusted

# 09. assumption_driven_clarification
run "$PYTHON" generate_responses.py clarify/algorithms/assumption_driven_clarification.py --split val --output_path assumption_driven_clarification.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/assumption_driven_clarification.jsonl --force_rerun --generation_path assumption_driven_clarification.jsonl --submit SteveChen --trusted

# 10. witness_probe_v2
run "$PYTHON" generate_responses.py clarify/algorithms/witness_probe_v2.py --split val --output_path witness_probe_v2_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/witness_probe_v2_results.jsonl --force_rerun --generation_path witness_probe_v2_output.jsonl --submit zhangchuangnankai --trusted

# 11. req_forge
run "$PYTHON" generate_responses.py clarify/algorithms/req_forge.py --split val --output_path req_forge_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/req_forge_results.jsonl --force_rerun --generation_path req_forge_output.jsonl --submit 'Rubber Duckers' --trusted

# 12. structured_clarifier
run "$PYTHON" generate_responses.py clarify/algorithms/structured_clarifier.py --split val --output_path structured_clarifier_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/structured_clarifier_results.jsonl --force_rerun --generation_path structured_clarifier_output.jsonl --submit BALabers --trusted

# 13. skywalker
run "$PYTHON" generate_responses.py clarify/algorithms/skywalker.py --split val --output_path skywalker_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/skywalker_results.jsonl --force_rerun --generation_path skywalker_output.jsonl --submit SkyWalker --trusted

# 14. wse_clarifier
run "$PYTHON" generate_responses.py clarify/algorithms/wse_clarifier.py --split val --output_path wse_clarifier_output.jsonl --max_workers 32 --max_clarification_turns 2 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/wse_clarifier_results.jsonl --force_rerun --generation_path wse_clarifier_output.jsonl --submit WiSE --trusted

# 15. zarutskiy_clarifier
run "$PYTHON" generate_responses.py clarify/algorithms/zarutskiy_clarifier.py --split val --output_path zarutskiy_clarifier_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/zarutskiy_clarifier_results.jsonl --force_rerun --generation_path zarutskiy_clarifier_output.jsonl --submit zarutskiysy --trusted

# 16. myteam_clarifier
run "$PYTHON" generate_responses.py clarify/algorithms/myteam_clarifier.py --split val --output_path myteam_clarifier_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/myteam_clarifier_results.jsonl --force_rerun --generation_path myteam_clarifier_output.jsonl --submit 'Hitsz Hago' --trusted

# 17. decision_clarify
run "$PYTHON" generate_responses.py clarify/algorithms/decision_clarify.py --split val --output_path decision_clarify_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/decision_clarify_results.jsonl --force_rerun --generation_path decision_clarify_output.jsonl --submit 'WEI Lab' --trusted

# 18. omega
run "$PYTHON" generate_responses.py clarify/algorithms/omega.py --split val --output_path omega_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/omega_results.jsonl --force_rerun --generation_path omega_output.jsonl --submit OmegaTeam --trusted

# 19. reqclarify
run "$PYTHON" generate_responses.py clarify/algorithms/reqclarify.py --split val --output_path reqclarify_output.jsonl --max_workers 32 --max_clarification_turns 1 --temperature 0.0 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/reqclarify_results.jsonl --force_rerun --generation_path reqclarify_output.jsonl --submit 'NEXUS Lab' --trusted

# 20. softsec_adaptive
run "$PYTHON" generate_responses.py clarify/algorithms/softsec_adaptive.py --split val --output_path softsec_adaptive_output.jsonl --max_workers 32 --max_clarification_turns 10 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/softsec_adaptive_results.jsonl --force_rerun --generation_path softsec_adaptive_output.jsonl --submit SoftSec --trusted

# 21. shw_clarifier
run "$PYTHON" generate_responses.py clarify/algorithms/shw_clarifier.py --split val --output_path shw_clarifier_output.jsonl --max_workers 32 --max_clarification_turns 3 --decision_model openai/gpt-6-luna --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/shw_clarifier_results.jsonl --force_rerun --generation_path shw_clarifier_output.jsonl --submit SHW --trusted

# 22. clarifact
run "$PYTHON" generate_responses.py clarify/algorithms/clarifact.py --split val --output_path clarifact_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/clarifact_results.jsonl --force_rerun --generation_path clarifact_output.jsonl --submit KeepGoing-Z --trusted

# 23. laaser_contract
run "$PYTHON" generate_responses.py clarify/algorithms/laaser_contract.py --split val --output_path laaser_contract_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/laaser_contract_results.jsonl --force_rerun --generation_path laaser_contract_output.jsonl --submit 'LAASeR - LIST' --trusted

# 24. lastx_clarification
run "$PYTHON" generate_responses.py clarify/algorithms/lastx_clarification.py --split val --output_path lastx_clarification_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/lastx_clarification_results.jsonl --force_rerun --generation_path lastx_clarification_output.jsonl --submit LastX --trusted

# 25. qlarify
run "$PYTHON" generate_responses.py clarify/algorithms/qlarify.py --split val --output_path qlarify_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/qlarify_results.jsonl --force_rerun --generation_path qlarify_output.jsonl --submit TaG --trusted

# 26. flowchart_clarify
run "$PYTHON" generate_responses.py clarify/algorithms/flowchart_clarify.py --split val --output_path flowchart_clarify_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/flowchart_clarify_results.jsonl --force_rerun --generation_path flowchart_clarify_output.jsonl --submit Hougar --trusted

# 27. kloer
run "$PYTHON" generate_responses.py clarify/algorithms/kloer.py --split val --output_path kloer_output.jsonl --max_workers 32 --max_clarification_turns 1 --num_samples 3 --refuse_low_quality_questions True --clarification_model "$CLARIFICATION_MODEL"
run "$PYTHON" evaluate_responses.py --split val --max_workers 32 --output_path docs/data/raw/kloer_results.jsonl --force_rerun --generation_path kloer_output.jsonl --submit Kloer --trusted
