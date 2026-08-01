from pathlib import Path

import yaml

def read_yaml_file(config_file_path):
    with open(config_file_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("The configuration file must contain a YAML mapping")

    return config

def read_source_codes(source_code_paths):
    if isinstance(source_code_paths, str):
        source_code_paths = [source_code_paths]

    source_codes = {}
    for path in source_code_paths:
        with open(path, "r", encoding="utf-8") as source_file:
            source_codes[Path(path).name] = source_file.read()

    return source_codes
