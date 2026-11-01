from __future__ import annotations

import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import geometric_mean
from time import perf_counter
from typing import Any

import yaml


_LASER_ROOT = Path(__file__).resolve().parent.parent
_COMPILER_REPORT_LIMIT = 4000
_PERF_STAT_LIMIT = 4000
_PERF_EVENTS = (
    "cache-misses,cache-references,"
    "L1-dcache-load-misses,L1-dcache-loads,"
    "LLC-load-misses,LLC-loads,"
    "instructions,cycles"
)
_COMPILER_REPORT_NOISE = re.compile(
    r"polybench_timer|polybench_alloc_data|print_array|__builtin_f"
    r"|fprintf|fputc|fwrite|free/\d"
    r"|function body not available"
    r"|will not early inline"
    r"|Considering inline candidate"
    r"|statement clobbers memory"
    r"|Unit growth for small function"
    r"|Inlined \d+ calls"
    r"|consider run-time aliasing"
    r"|\*\*\*\*\*"
)


def read_yaml_file(config_file_path):
    with open(config_file_path, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("The configuration file must contain a YAML mapping")

    return config


_SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}


def resolve_source_files(source_file: Any) -> list[Path]:
    """Expand ``kernel.source.file`` into the source files to compile.

    It may be one path or a list; directories contribute their C/C++ files
    (sorted, non-recursive). Relative paths are resolved from the LASeR root.
    """
    raw_paths = source_file if isinstance(source_file, (list, tuple)) else [source_file]
    files: list[Path] = []
    for raw_path in raw_paths:
        path = Path(str(raw_path))
        if not path.is_absolute():
            path = _LASER_ROOT / path
        if path.is_dir():
            files.extend(
                sorted(
                    child
                    for child in path.iterdir()
                    if child.is_file() and child.suffix in _SOURCE_SUFFIXES
                )
            )
        else:
            files.append(path)
    return files


def cli_flag_arguments(
    execution_config: dict[str, Any], values: dict[str, Any]
) -> list[str]:
    """Return ``[flag, value, ...]`` for parameters in ``execution.cli_flag_map``.

    Some benchmarks take a tuning value as a program option instead of (or in
    addition to) an environment variable, e.g. lud's ``-n`` thread count.
    """
    arguments: list[str] = []
    for parameter_name, flag in (execution_config.get("cli_flag_map") or {}).items():
        value = values.get(parameter_name)
        if value is None or value == "":
            continue
        arguments.extend([str(flag), str(value)])
    return arguments


def baseline_run_arguments(execution_config: dict[str, Any]) -> list[str]:
    """Run arguments for the reference baseline (values from ``baseline_env``)."""
    return [
        *(str(argument) for argument in execution_config.get("run_args", [])),
        *cli_flag_arguments(execution_config, execution_config.get("baseline_env", {})),
    ]


def read_source_codes(source_code_paths):
    source_codes = {}
    for path in resolve_source_files(source_code_paths):
        with open(path, "r", encoding="utf-8") as source_file:
            source_codes[path.name] = source_file.read()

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


def generate_compiler_details(
    source_file: str,
    compile_flags: list[str],
    include_dirs: list[str],
    compiler: str = "gcc",
) -> str:
    """Collect and clean a compiler optimization report as done by SAGA.

    The `compiler` argument selects the compiler executable (e.g. 'gcc' or 'clang').
    """
    resolved_include_dirs = [
        path if Path(path).is_absolute() else str(_LASER_ROOT / path)
        for path in include_dirs
    ]

    reports: list[str] = []
    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            for index, source_path in enumerate(resolve_source_files(source_file)):
                output_file = Path(temporary_directory) / f"opt_report_{index}.o"
                report_file = Path(temporary_directory) / f"opt_report_{index}.txt"

                flags = [flag for flag in compile_flags if "-fopt-info" not in flag]
                flags.extend(["-c", f"-fopt-info-all={report_file}"])

                command = [compiler, *flags, str(source_path), "-o", str(output_file)]
                for include_directory in resolved_include_dirs:
                    command.extend(["-I", include_directory])

                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )

                if report_file.exists():
                    raw_report = report_file.read_text(encoding="utf-8")
                    reports.append(_clean_compiler_report(raw_report, str(source_path)))
                elif result.stderr:
                    reports.append(result.stderr[:_COMPILER_REPORT_LIMIT])
    except (OSError, subprocess.SubprocessError):
        pass
    return "\n".join(report for report in reports if report)[:_COMPILER_REPORT_LIMIT]


def collect_baseline_measurements(
    source_file: str,
    compile_flags: list[str],
    include_dirs: list[str],
    run_args: list[str] | None = None,
    environment: dict[str, Any] | None = None,
    compiler: str = "gcc",
    baseline_runs: int = 1,
    warmup_runs: int = 0,
    timeout_seconds: float = 120,
    timing_method: str = "internal",
    timing_pattern: str | None = None,
    timing_unit: str = "seconds",
    fixed_environment: dict[str, Any] | None = None,
    clear_environment_prefix: str | None = None,
    collect_performance_counters: bool = True,
) -> tuple[float | None, str]:
    """Compile once, then measure the baseline runtime and perf counters.

    Warmups are discarded and the geometric mean of the successful measured
    runs is the baseline. The temporary executable is reused for ``perf stat``.
    """
    source_paths = resolve_source_files(source_file)

    resolved_include_dirs = [
        path if Path(path).is_absolute() else str(_LASER_ROOT / path)
        for path in include_dirs
    ]

    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            baseline_binary = Path(temporary_directory) / "baseline_bin"
            flags = [
                flag
                for flag in compile_flags
                if flag != "-c" and not flag.startswith("-fopt-info")
            ]
            command = [
                compiler,
                *flags,
                *(str(source_path) for source_path in source_paths),
                "-o",
                str(baseline_binary),
                "-lm",
            ]
            for include_directory in resolved_include_dirs:
                command.extend(["-I", include_directory])

            compilation = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if compilation.returncode != 0:
                return None, ""

            process_environment = _build_process_environment(
                environment=environment,
                fixed_environment=fixed_environment,
                clear_environment_prefix=clear_environment_prefix,
            )
            baseline_runtime = measure_baseline_runtime(
                str(baseline_binary),
                run_args=run_args,
                environment=process_environment,
                baseline_runs=baseline_runs,
                warmup_runs=warmup_runs,
                timeout_seconds=timeout_seconds,
                timing_method=timing_method,
                timing_pattern=timing_pattern,
                timing_unit=timing_unit,
            )
            perf_stat = ""
            if collect_performance_counters:
                perf_stat = collect_perf_stat(
                    str(baseline_binary),
                    run_args=run_args,
                    environment=process_environment,
                )
            return baseline_runtime, perf_stat
    except (OSError, subprocess.SubprocessError):
        return None, ""


def collect_configuration_runtime(
    app_config: dict[str, Any],
    parameters: dict[str, Any],
    compiler: str = "gcc",
) -> float | None:
    """Compile and time one env-var configuration using the baseline runner.

    The parameter-to-process translation mirrors SAGA's env-var execution
    path: compiler parameters extend the source's base flags, environment
    parameters become per-run overrides, and CLI parameters become
    ``--name value`` arguments. Configuration runs use ``timed_runs`` while
    retaining the baseline warmup and timing settings.
    """
    kernel_config = app_config["kernel"]
    source_config = kernel_config["source"]
    execution_config = kernel_config.get("execution", {})

    if execution_config.get("parameter_passing") != "env_vars":
        raise ValueError(
            "Configuration execution currently requires "
            "execution.parameter_passing: env_vars"
        )

    compile_flags = list(source_config.get("compile_flags", []))
    compiler_flag_map = execution_config.get("compiler_flag_map", {})
    for parameter_name in execution_config.get("compiler_flag_parameters", []):
        value = str(parameters.get(parameter_name, ""))
        mapped_flag = compiler_flag_map.get(parameter_name, {}).get(value, "")
        if isinstance(mapped_flag, list):
            compile_flags.extend(str(flag) for flag in mapped_flag if flag)
        elif mapped_flag:
            compile_flags.append(str(mapped_flag))

    environment = {
        parameter_name: str(parameters[parameter_name])
        for parameter_name in execution_config.get("env_var_parameters", [])
        if parameter_name in parameters
    }

    run_args = list(execution_config.get("run_args", []))
    for parameter_name in execution_config.get("cli_arg_parameters", []):
        value = parameters.get(parameter_name)
        if value is None:
            continue
        if isinstance(value, list):
            value = ",".join(str(item) for item in value)
        run_args.extend([f"--{parameter_name}", str(value)])
    run_args.extend(cli_flag_arguments(execution_config, parameters))

    runtime, _ = collect_baseline_measurements(
        source_file=source_config["file"],
        compile_flags=compile_flags,
        include_dirs=source_config.get("include_dirs", []),
        run_args=run_args,
        environment=environment,
        compiler=compiler,
        baseline_runs=execution_config.get(
            "timed_runs",
            execution_config.get("baseline_runs", 1),
        ),
        warmup_runs=execution_config.get("warmup_runs", 0),
        timeout_seconds=execution_config.get("timeout_seconds", 120),
        timing_method=execution_config.get("timing_method", "internal"),
        timing_pattern=execution_config.get("timing_pattern"),
        timing_unit=execution_config.get("timing_unit", "seconds"),
        fixed_environment=execution_config.get("fixed_env", {}),
        clear_environment_prefix=execution_config.get("clear_env_prefix"),
        collect_performance_counters=False,
    )
    return runtime


def measure_baseline_runtime(
    baseline_binary_path: str,
    run_args: list[str] | None = None,
    environment: dict[str, str] | None = None,
    baseline_runs: int = 1,
    warmup_runs: int = 0,
    timeout_seconds: float = 120,
    timing_method: str = "internal",
    timing_pattern: str | None = None,
    timing_unit: str = "seconds",
) -> float | None:
    """Return the geometric-mean runtime after warmup and timed runs."""
    if not Path(baseline_binary_path).exists() or baseline_runs < 1:
        return None

    runtimes: list[float] = []
    total_runs = warmup_runs + baseline_runs

    for run_index in range(total_runs):
        try:
            started = perf_counter()
            result = subprocess.run(
                [
                    baseline_binary_path,
                    *(str(argument) for argument in (run_args or [])),
                ],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                cwd=_LASER_ROOT,
                env=environment,
            )
            wall_time = perf_counter() - started
        except (OSError, subprocess.SubprocessError):
            return None

        if result.returncode != 0:
            return None
        if run_index < warmup_runs:
            continue

        runtime = _extract_runtime(
            result.stdout,
            result.stderr,
            wall_time,
            timing_method,
            timing_pattern,
            timing_unit,
        )
        runtimes.append(runtime)

    if not runtimes or any(runtime <= 0 for runtime in runtimes):
        return None
    return geometric_mean(runtimes)


def collect_perf_stat(
    baseline_binary_path: str,
    run_args: list[str] | None = None,
    environment: dict[str, Any] | None = None,
) -> str:
    """Run perf stat on a baseline binary and return its raw stderr output."""
    if not Path(baseline_binary_path).exists():
        return ""

    process_environment = environment or os.environ.copy()

    try:
        result = subprocess.run(
            [
                "perf",
                "stat",
                "-e",
                _PERF_EVENTS,
                baseline_binary_path,
                *(str(argument) for argument in (run_args or [])),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=_LASER_ROOT,
            env=process_environment,
        )
        return result.stderr[:_PERF_STAT_LIMIT]
    except (OSError, subprocess.SubprocessError):
        return ""


def _build_process_environment(
    environment: dict[str, Any] | None,
    fixed_environment: dict[str, Any] | None,
    clear_environment_prefix: str | None,
) -> dict[str, str]:
    process_environment = os.environ.copy()
    if clear_environment_prefix:
        process_environment = {
            key: value
            for key, value in process_environment.items()
            if not key.startswith(clear_environment_prefix)
        }

    for overrides in (fixed_environment or {}, environment or {}):
        for key, value in overrides.items():
            if value == "":
                process_environment.pop(key, None)
            else:
                process_environment[key] = str(value)
    return process_environment


def _extract_runtime(
    stdout: str,
    stderr: str,
    wall_time: float,
    timing_method: str,
    timing_pattern: str | None,
    timing_unit: str,
) -> float:
    if timing_method == "stdout" and timing_pattern:
        match = re.search(timing_pattern, stdout) or re.search(timing_pattern, stderr)
        if match is not None:
            try:
                runtime = float(match.group(1))
                return runtime / 1000.0 if timing_unit == "ms" else runtime
            except (IndexError, ValueError):
                pass
    elif timing_method == "polybench":
        for line in reversed(stderr.strip().splitlines()):
            if re.fullmatch(r"\d+\.?\d*", line.strip()):
                return float(line.strip())

    return wall_time


def _clean_compiler_report(raw_report: str, source_file: str) -> str:
    filename = Path(source_file).name
    path_prefix = re.compile(r"^[^\s:]+/" + re.escape(filename) + r":")
    cleaned_lines = []

    for line in raw_report.splitlines():
        if _COMPILER_REPORT_NOISE.search(line):
            continue
        cleaned_lines.append(path_prefix.sub(f"{filename}:", line))

    return "\n".join(cleaned_lines)[:_COMPILER_REPORT_LIMIT]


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
