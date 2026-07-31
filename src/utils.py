import yaml

def read_yaml_file(config_file_path):
    with open(config_file_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("The configuration file must contain a YAML mapping")

    return config