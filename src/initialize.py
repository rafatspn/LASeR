import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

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

def get_search_space_size(search_space: dict[str, dict[str, Any]]) -> int:
    """Return the search-space size using SAGA's domain product calculation."""
    total = 1
    for parameter in search_space.values():
        if parameter.get("type") == "discrete":
            values = parameter.get("values")
            domain_size = len(values) if values else 1
        else:
            parameter_range = parameter.get("range")
            valid_range = (
                parameter_range
                if parameter_range and len(parameter_range) == 2
                else None
            )
            minimum = valid_range[0] if valid_range else None
            maximum = valid_range[1] if valid_range else None
            step = parameter.get("step") or 1
            domain_size = (
                len(range(minimum, maximum + 1, step))
                if minimum is not None and maximum is not None
                else 1
            )
        total *= max(domain_size, 1)
    return total


def get_hardware_details() -> dict[str, Any]:
    """Return the live hardware profile used for online tuning."""
    l1_cache_kb, l2_cache_kb, l3_cache_kb = _get_cache_sizes_kb()
    logical_cores = os.cpu_count() or 1

    return {
        "cpu_model": _get_cpu_model(),
        "physical_cores": _get_physical_core_count(logical_cores),
        "logical_cores": logical_cores,
        "l1_cache_kb": l1_cache_kb,
        "l2_cache_kb": l2_cache_kb,
        "l3_cache_kb": l3_cache_kb,
        "memory_gb": _get_memory_gb(),
        "numa_nodes": _get_numa_nodes(),
        "compiler": "gcc",
        "compiler_version": _get_gcc_version(),
        "openmp_version": _get_openmp_version(),
        "os": platform.system(),
        "kernel_version": platform.release(),
    }


def _get_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpu_info:
            for line in cpu_info:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _get_physical_core_count(logical_cores: int) -> int:
    physical_cores: set[tuple[str, str]] = set()
    physical_id = None
    core_id = None

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpu_info:
            for line in cpu_info:
                if not line.strip():
                    if physical_id is not None and core_id is not None:
                        physical_cores.add((physical_id, core_id))
                    physical_id = None
                    core_id = None
                elif line.startswith("physical id"):
                    physical_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[1].strip()

            if physical_id is not None and core_id is not None:
                physical_cores.add((physical_id, core_id))
    except OSError:
        pass

    return len(physical_cores) or logical_cores


def _get_cache_sizes_kb() -> tuple[int, int, int]:
    level_map: dict[str, int] = {}
    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")

    try:
        cache_directories = sorted(cache_root.iterdir())
    except OSError:
        cache_directories = []

    for cache_directory in cache_directories:
        try:
            level = int((cache_directory / "level").read_text().strip())
            cache_type = (cache_directory / "type").read_text().strip()
            size = _parse_size_kb((cache_directory / "size").read_text().strip())
            key = f"L{level}_{cache_type}"
            level_map[key] = max(size, level_map.get(key, 0))
        except (OSError, ValueError):
            continue

    l1_cache_kb = level_map.get("L1_Data", level_map.get("L1_Unified", 0))
    l2_cache_kb = level_map.get("L2_Unified", level_map.get("L2_Data", 0))
    l3_cache_kb = level_map.get("L3_Unified", level_map.get("L3_Data", 0))
    return l1_cache_kb, l2_cache_kb, l3_cache_kb


def _get_memory_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as memory_info:
            for line in memory_info:
                if line.startswith("MemTotal:"):
                    memory_kb = int(line.split()[1])
                    return round(memory_kb / (1024 ** 2), 2)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def _get_numa_nodes() -> int:
    try:
        result = subprocess.run(
            ["numactl", "--hardware"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        for line in result.stdout.splitlines():
            if line.startswith("available:"):
                return int(line.split()[1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass

    numa_root = Path("/sys/devices/system/node")
    try:
        numa_nodes = [
            path for path in numa_root.iterdir() if path.name.startswith("node")
        ]
    except OSError:
        numa_nodes = []
    return len(numa_nodes) or 1


def _get_gcc_version() -> str:
    try:
        result = subprocess.run(
            ["gcc", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unknown"


def _get_openmp_version() -> str:
    test_source = "#include <omp.h>\nint main(){return _OPENMP;}\n"
    try:
        result = subprocess.run(
            ["gcc", "-fopenmp", "-dM", "-E", "-x", "c", "-"],
            input=test_source,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        for line in result.stdout.splitlines():
            if "_OPENMP" in line:
                parts = line.split()
                if len(parts) >= 3:
                    return f"OpenMP {parts[2]}"
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _parse_size_kb(size: str) -> int:
    match = re.match(r"(\d+)\s*([KMG]?)", size.strip(), re.IGNORECASE)
    if match is None:
        return 0

    value = int(match.group(1))
    unit = match.group(2).upper()
    if unit == "M":
        return value * 1024
    if unit == "G":
        return value * 1024 * 1024
    return value
