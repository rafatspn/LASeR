#!/bin/bash

# Copy/paste this job script into a text file and submit with the command:
#    sbatch thefilename
# Job standard output will go to the file slurm-%j.out (where %j is the job ID)

#SBATCH --nodes=1   # Number of nodes to use
#SBATCH --ntasks-per-node=192   # Use 192 processor cores per node
#SBATCH --time=3-0:0:0   # Walltime limit (DD-HH:MM:SS)
#SBATCH --mem=256G   # Maximum memory per node
#SBATCH --constraint=zen5   # AMD EPYC 9655 nodes, so every tuner runs on identical hardware
#SBATCH --exclude=nova25-gpu-1,nova25-gpu-2,nova25-gpu-3,nova25-gpu-4,nova26-gpu-1,nova26-gpu-2   # zen5 GPU nodes have different CPUs
#SBATCH --job-name=hotspot3d_tuning   # Job name

# LOAD MODULES, INSERT CODE, AND RUN YOUR PROGRAMS HERE

module load gcc/11.4.1-viftdhi

LASER_ROOT=/lustre/hdd/LAS/jannesar-lab/araf/AgenticTuner/LASeR
cd "$LASER_ROOT" || exit 1

source "$LASER_ROOT/tuner_env/bin/activate"

ENV_FILE="$LASER_ROOT/.env"
if [[ ! -f "$ENV_FILE" ]]; then
	printf 'Missing environment file: %s\n' "$ENV_FILE" >&2
	exit 1
fi
set -a
source "$ENV_FILE"
set +a

# LASeR runs once per OpenRouter model, in this order. Override with a
# space-separated list, e.g. TUNING_LLMS="openrouter:moonshotai/kimi-k3".
DEFAULT_TUNING_LLMS=(
	openrouter:moonshotai/kimi-k3
	openrouter:deepseek/deepseek-v4-pro-0813
	openrouter:openai/gpt-oss-120b
	openrouter:google/gemini-3.1-pro-preview
)
if [[ -n "${TUNING_LLMS:-}" ]]; then
	read -r -a TUNING_LLMS <<<"$TUNING_LLMS"
else
	TUNING_LLMS=("${DEFAULT_TUNING_LLMS[@]}")
fi

# Auto-detect compiler from environment/module and pass to the script
COMPILER_BIN=$(which gcc 2>/dev/null || which cc 2>/dev/null || echo gcc)
APP_CONFIG=${APP_CONFIG:-$LASER_ROOT/config/hotspot3d.yaml}
if (( $# > 0 )); then
	TUNER=("$@")
else
	TUNER=(laser opentuner ytopt bliss gptune)
fi

# Experiment controls. TOTAL_BUDGET applies to every tuner;
# SAMPLES_PER_ITERATION applies only to LASeR.
TOTAL_BUDGET=${TOTAL_BUDGET:-200}
SAMPLES_PER_ITERATION=${SAMPLES_PER_ITERATION:-100}
# Number of LASeR tuning iterations (one generation batch each).
LASER_ITERATIONS=${LASER_ITERATIONS:-1}
SEED=${SEED:-42}
BENCHMARK=${BENCHMARK:-$(basename "$APP_CONFIG" .yaml)}
OUTPUT=${OUTPUT:-$LASER_ROOT/results/$BENCHMARK}
RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S_%N)}

mkdir -p "$OUTPUT/logs" "$OUTPUT/timings" "$OUTPUT/db"

if [[ ! "$TOTAL_BUDGET" =~ ^[1-9][0-9]*$ ]]; then
	printf 'TOTAL_BUDGET must be a positive integer; received %q.\n' \
		"$TOTAL_BUDGET" >&2
	exit 2
fi
if [[ ! "$SAMPLES_PER_ITERATION" =~ ^[1-9][0-9]*$ ]]; then
	printf 'SAMPLES_PER_ITERATION must be a positive integer; received %q.\n' \
		"$SAMPLES_PER_ITERATION" >&2
	exit 2
fi

detect_hardware_kind() {
	local configured_kind
	configured_kind=$(awk '$1 == "backend:" {print tolower($2); exit}' "$APP_CONFIG")
	case "$configured_kind" in
	cpu | openmp)
		printf '%s\n' cpu
		;;
	gpu | cuda | hip | rocm)
		printf '%s\n' gpu
		;;
	*)
		if command -v nvidia-smi >/dev/null 2>&1 \
			&& nvidia-smi -L >/dev/null 2>&1; then
			printf '%s\n' gpu
		else
			printf '%s\n' cpu
		fi
		;;
	esac
}

detect_hardware_vendor() {
	local hardware_kind=$1
	local vendor_id
	if [[ "$hardware_kind" == gpu ]]; then
		if command -v nvidia-smi >/dev/null 2>&1 \
			&& nvidia-smi -L >/dev/null 2>&1; then
			printf '%s\n' nvidia
		elif command -v rocm-smi >/dev/null 2>&1 \
			|| command -v rocminfo >/dev/null 2>&1; then
			printf '%s\n' amd
		elif command -v xpu-smi >/dev/null 2>&1; then
			printf '%s\n' intel
		else
			printf '%s\n' unknown
		fi
		return
	fi

	if command -v lscpu >/dev/null 2>&1; then
		vendor_id=$(lscpu | awk -F: '$1 ~ /^Vendor ID/ {gsub(/[[:space:]]/, "", $2); print $2; exit}')
	elif [[ -r /proc/cpuinfo ]]; then
		vendor_id=$(awk -F: '$1 ~ /^vendor_id/ {gsub(/[[:space:]]/, "", $2); print $2; exit}' /proc/cpuinfo)
	else
		vendor_id=""
	fi
	case "$vendor_id" in
	AuthenticAMD)
		printf '%s\n' amd
		;;
	GenuineIntel)
		printf '%s\n' intel
		;;
	*)
		printf '%s\n' unknown
		;;
	esac
}

HARDWARE_KIND=${HARDWARE_KIND:-$(detect_hardware_kind)}
HARDWARE_KIND=${HARDWARE_KIND,,}
HARDWARE_VENDOR=${HARDWARE_VENDOR:-$(detect_hardware_vendor "$HARDWARE_KIND")}
HARDWARE_VENDOR=${HARDWARE_VENDOR,,}
if [[ ! "$HARDWARE_KIND" =~ ^[a-z0-9_-]+$ \
	|| ! "$HARDWARE_VENDOR" =~ ^[a-z0-9_-]+$ ]]; then
	printf 'Invalid hardware labels: kind=%q vendor=%q\n' \
		"$HARDWARE_KIND" "$HARDWARE_VENDOR" >&2
	exit 2
fi

log_hardware_details() {
	local tuner=$1
	local budget=$2
	printf '%s\n' '===== Hardware and job details ====='
	printf 'timestamp_utc: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
	printf 'hostname: %s\n' "$(hostname)"
	printf 'tuner: %s\n' "$tuner"
	printf 'evaluation_budget: %s\n' "$budget"
	printf 'benchmark: %s\n' "$BENCHMARK"
	printf 'hardware_kind: %s\n' "$HARDWARE_KIND"
	printf 'hardware_vendor: %s\n' "$HARDWARE_VENDOR"
	printf 'slurm_job_id: %s\n' "${SLURM_JOB_ID:-not-running-under-slurm}"
	printf 'slurm_job_nodelist: %s\n' "${SLURM_JOB_NODELIST:-unavailable}"
	printf 'slurm_cpus_on_node: %s\n' "${SLURM_CPUS_ON_NODE:-unavailable}"
	printf 'slurm_job_cpus_per_node: %s\n' "${SLURM_JOB_CPUS_PER_NODE:-unavailable}"
	printf 'slurm_mem_per_node_mb: %s\n' "${SLURM_MEM_PER_NODE:-unavailable}"
	printf 'slurm_gpus: %s\n' "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-unavailable}}"

	printf '%s\n' '----- OS and CPU -----'
	uname -a
	if command -v lscpu >/dev/null 2>&1; then
		lscpu
	else
		printf '%s\n' 'lscpu: unavailable'
	fi
	if command -v taskset >/dev/null 2>&1; then
		taskset -pc "$$"
	fi

	printf '%s\n' '----- Memory and NUMA -----'
	if command -v free >/dev/null 2>&1; then
		free -h
	else
		printf '%s\n' 'free: unavailable'
	fi
	if command -v numactl >/dev/null 2>&1; then
		numactl --hardware
	else
		printf '%s\n' 'numactl: unavailable'
	fi

	printf '%s\n' '----- GPU -----'
	if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
		nvidia-smi --query-gpu=name,uuid,memory.total,driver_version \
			--format=csv,noheader
	else
		printf '%s\n' 'NVIDIA GPU: unavailable'
	fi

	printf '%s\n' '----- Compiler -----'
	printf 'compiler_path: %s\n' "$COMPILER_BIN"
	"$COMPILER_BIN" --version
	printf '%s\n' '===== End hardware and job details ====='
}

# Run each tuner once with TOTAL_BUDGET. Run all tuners by default, or pass one
# or more tuner names:
#   TOTAL_BUDGET=200 SAMPLES_PER_ITERATION=100 LASER_ITERATIONS=1 \
#   sbatch scripts/run_laser.sh laser
#   sbatch scripts/run_laser.sh opentuner ytopt bliss gptune
# Filename-safe model name, e.g. kimi-k3 or gpt-oss-120b_batch.
model_tag() {
	printf '%s' "${1##*/}" | tr -c 'A-Za-z0-9._-' '_'
}

# OpenRouter provider routing per model (JSON, see OPENROUTER_PROVIDER in
# src/analysis.py). For gpt-oss-120b, CoreWeave errors and Nebius returns no
# call when a specific tool call is forced, so route around them. For
# deepseek-v4-pro, Baidu truncates long outputs and reports finish=stop with no
# tool call, so a 40-configuration cold-start batch never arrives.
provider_routing() {
	case "$1" in
	*openai/gpt-oss-120b) printf '%s' '{"ignore":["CoreWeave","Nebius"]}' ;;
	*deepseek/deepseek-v4-pro*) printf '%s' '{"ignore":["Baidu"]}' ;;
	*) printf '' ;;
	esac
}

run_laser() {
	local tuning_llm=$1
	local result_stem
	# Only LASeR uses an LLM, so only its files carry the model name, e.g.
	# laser_kimi-k3_200evals_cpu_amd_<run_id>.csv
	result_stem="laser_$(model_tag "$tuning_llm")_${TOTAL_BUDGET}evals_${HARDWARE_KIND}_${HARDWARE_VENDOR}_${RUN_ID}"
	printf '===== LASeR model: %s =====\n' "$tuning_llm"
	local routing
	routing=$(provider_routing "$tuning_llm")
	printf 'openrouter_provider_routing: %s\n' "${routing:-default}"
	log_hardware_details laser "$TOTAL_BUDGET"
	# Each model gets its own evaluation database so runs stay independent:
	# a shared one would let later models reuse earlier models' evaluations.
	OPENROUTER_PROVIDER="$(provider_routing "$tuning_llm")" \
		python src/main.py --app_config "$APP_CONFIG" \
		--tuning_type "online" \
		--compiler "$COMPILER_BIN" \
		--tuning_llm "$tuning_llm" \
		--tuning-iterations "$LASER_ITERATIONS" \
		--cold-start-batch-size "$SAMPLES_PER_ITERATION" \
		--trend-window 15 \
		--evaluation-budget "$TOTAL_BUDGET" \
		--evaluation-csv "$OUTPUT/${result_stem}.csv" \
		--evaluation-db "$OUTPUT/db/${result_stem}.db" \
		--timing-json "$OUTPUT/timings/${result_stem}.json" \
		--log_file "$OUTPUT/logs/${result_stem}.log" ||
		printf 'LASeR run with %s failed; continuing.\n' "$tuning_llm" >&2
}

printf 'Using total evaluation budget: %s\n' "$TOTAL_BUDGET"
for tuner in "${TUNER[@]}"; do
	# Example: opentuner_200evals_cpu_amd_20260829_120000_123.csv
	RESULT_STEM="${tuner}_${TOTAL_BUDGET}evals_${HARDWARE_KIND}_${HARDWARE_VENDOR}_${RUN_ID}"
	RESULT_CSV="$OUTPUT/${RESULT_STEM}.csv"

	# Slurm captures this report in the job's .out file (LASeR logs per model).
	if [[ "$tuner" != laser ]]; then
		log_hardware_details "$tuner" "$TOTAL_BUDGET"
	fi

	case "$tuner" in
laser)
	: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY before running LASeR}"
	for tuning_llm in "${TUNING_LLMS[@]}"; do
		run_laser "$tuning_llm"
	done
	;;
opentuner)
	python -m baselines.run_opentuner \
		--app-config "$APP_CONFIG" \
		--budget "$TOTAL_BUDGET" \
		--seed "$SEED" \
		--compiler "$COMPILER_BIN" \
		--output "$RESULT_CSV"
	;;
ytopt)
	python -m baselines.run_ytopt \
		--app-config "$APP_CONFIG" \
		--budget "$TOTAL_BUDGET" \
		--seed "$SEED" \
		--learner RF \
		--compiler "$COMPILER_BIN" \
		--output "$RESULT_CSV"
	;;
bliss)
	python -m baselines.run_bliss \
		--app-config "$APP_CONFIG" \
		--budget "$TOTAL_BUDGET" \
		--seed "$SEED" \
		--n-init 1 \
		--compiler "$COMPILER_BIN" \
		--output "$RESULT_CSV"
	;;
gptune)
	# GPTune runs from its own venv (built by scripts/setup_gptune_env.sh)
	# because its pinned dependencies conflict with ytopt in tuner_env.
	GPTUNE_LITE_MODE=1 PYTHONWARNINGS=ignore \
		PYTHONPATH="$LASER_ROOT/gptune_env/GPTune:$LASER_ROOT" \
		"$LASER_ROOT/gptune_env/bin/python" -m baselines.run_gptune \
		--app-config "$APP_CONFIG" \
		--budget "$TOTAL_BUDGET" \
		--seed "$SEED" \
		--n-initial 10 \
		--compiler "$COMPILER_BIN" \
		--output "$RESULT_CSV"
	;;
*)
	echo "Unknown tuner '$tuner'. Choose: laser, opentuner, ytopt, bliss, or gptune." >&2
	exit 2
	;;
	esac
done
