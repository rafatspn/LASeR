#!/bin/bash

module load gcc/11.4.1-viftdhi

LASER_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$LASER_ROOT" || exit 1

source ./tuner_env/bin/activate

# Tuning analysis uses OpenRouter.
TUNING_LLM=openrouter:openai/gpt-4o-mini

# Auto-detect compiler from environment/module and pass to the script
COMPILER_BIN=$(which gcc 2>/dev/null || which cc 2>/dev/null || echo gcc)
APP_CONFIG=${APP_CONFIG:-$LASER_ROOT/config/hotspot3d.yaml}
TUNER=${1:-laser}
BUDGET=${BUDGET:-50}
SEED=${SEED:-42}
OUTPUT=${OUTPUT:-$LASER_ROOT/results/hotspot3d}

# Submit each tuner as a separate job, for example:
#   sbatch scripts/run_laser.sh laser
#   sbatch scripts/run_laser.sh opentuner
#   sbatch scripts/run_laser.sh ytopt
#   sbatch scripts/run_laser.sh bliss
case "$TUNER" in
laser)
	: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY before running LASeR}"
	python src/main.py --app_config "$APP_CONFIG" \
		--tuning_type "online" \
		--compiler "$COMPILER_BIN" \
		--tuning_llm "$TUNING_LLM" \
		--tuning-iterations 2
	;;
opentuner)
	python -m baselines.run_opentuner \
		--app-config "$APP_CONFIG" \
		--budget "$BUDGET" \
		--seed "$SEED" \
		--compiler "$COMPILER_BIN" \
		--output "$OUTPUT/baselines"
	;;
ytopt)
	python -m baselines.run_ytopt \
		--app-config "$APP_CONFIG" \
		--budget "$BUDGET" \
		--seed "$SEED" \
		--learner RF \
		--compiler "$COMPILER_BIN" \
		--output "$OUTPUT/baselines"
	;;
bliss)
	python -m baselines.run_bliss \
		--app-config "$APP_CONFIG" \
		--budget "$BUDGET" \
		--seed "$SEED" \
		--n-init 1 \
		--compiler "$COMPILER_BIN" \
		--output "$OUTPUT/baselines"
	;;
*)
	echo "Unknown tuner '$TUNER'. Choose: laser, opentuner, ytopt, or bliss." >&2
	exit 2
	;;
esac
