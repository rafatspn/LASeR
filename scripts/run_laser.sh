module load gcc/11.4.1-viftdhi

source ./tuner_env/bin/activate

# Auto-detect compiler from environment/module and pass to the script
COMPILER_BIN=$(which gcc 2>/dev/null || which cc 2>/dev/null || echo gcc)
python src/main.py --app_config /lustre/hdd/LAS/jannesar-lab/araf/AgenticTuner/LASeR/config/hotspot3d.yaml \
	--tuning_type "online" \
	--compiler "$COMPILER_BIN"
