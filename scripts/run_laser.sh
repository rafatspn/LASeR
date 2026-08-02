module load gcc/11.4.1-viftdhi

source ./tuner_env/bin/activate

python src/main.py --app_config /lustre/hdd/LAS/jannesar-lab/araf/AgenticTuner/LASeR/config/hotspot3d.yaml \
--tuning_type "online"
