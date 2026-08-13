"""Tuning-parameter patterns for LaSER's deterministic code-site extraction."""

from __future__ import annotations

from typing import Any


PARAMETER_PATTERNS: dict[str, dict[str, list[str]]] = {
    "openmp": {
        "num_threads": [
            "omp_set_num_threads",
            "num_threads(",
            "#pragma omp parallel",
        ],
        "schedule": [
            "schedule(static",
            "schedule(dynamic",
            "schedule(guided",
            "schedule(auto",
            "schedule(runtime",
        ],
        "chunk_size": ["schedule("],
        "collapse": ["collapse("],
    },
    "kokkos": {
        "team_size": ["TeamPolicy", "team_size(", "LULESH_TEAM_SIZE"],
        "LULESH_TEAM_SIZE": ["TeamPolicy", "team_size(", "LULESH_TEAM_SIZE"],
        "vector_length": [
            "TeamPolicy",
            "vector_length(",
            "ThreadVectorRange",
            "LULESH_VECTOR_LENGTH",
        ],
        "LULESH_VECTOR_LENGTH": [
            "TeamPolicy",
            "vector_length(",
            "ThreadVectorRange",
            "LULESH_VECTOR_LENGTH",
        ],
        "league_size": ["TeamPolicy", "league_size("],
        "scratch_size": ["scratch_size(", "ScratchSpace"],
        "memory_space": ["MemorySpace", "CudaSpace", "HIPSpace"],
        "node_chunk": ["LULESH_NODE_CHUNK", "league_rank()"],
        "LULESH_NODE_CHUNK": ["LULESH_NODE_CHUNK", "league_rank()"],
        "atomic": ["do_atomic", "Kokkos::atomic_add"],
        "balance": ["opts.balance", "opts->balance", "CreateRegionIndexSets"],
        "region_cost": ["opts.cost", "opts->cost", "domain.cost()"],
    },
    "cuda": {
        "block_size": ["<<<", "dim3", "blockDim"],
        "grid_size": ["<<<", "dim3", "gridDim"],
        "shared_memory": ["__shared__", "extern __shared__"],
    },
    "hip": {
        "block_size": ["hipLaunchKernelGGL", "dim3", "<<<"],
        "grid_size": ["hipLaunchKernelGGL", "dim3", "<<<"],
        "shared_memory": ["__shared__"],
    },
    "compile_flags": {},
    "mixed": {
        "coarsen": [
            "BoomerAMGSetCoarsenType",
            "-hmis",
            "-cljp",
            "-pmis",
            "-falgout",
            "-ruge",
        ]
    },
    "custom": {},
}

INDIRECT_PARAMETERS: dict[str, list[str]] = {
    "openmp": [
        "tile_size",
        "tile_size_i",
        "tile_size_j",
        "tile_size_k",
        "tile_size_x",
        "tile_size_y",
        "OMP_PROC_BIND",
        "OMP_PLACES",
        "OMP_WAIT_POLICY",
        "OPT_LEVEL",
        "opt_level",
        "LTO",
        "lto",
        "arch_flag",
    ],
    "compile_flags": ["compiler_opt", "opt_level", "arch_flag"],
}


def get_patterns_for_config(app_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Classify every configured parameter as direct/indirect/external/unknown."""
    kernel = app_config.get("kernel", {})
    tuning = kernel.get("tuning")
    if not isinstance(tuning, dict):
        return {}

    tuning_type = tuning.get("type", "")
    parameters = kernel.get("tuning_parameters", {})
    result: dict[str, dict[str, Any]] = {}

    for parameter_name in parameters:
        if tuning_type == "custom":
            patterns = list((tuning.get("patterns") or {}).get(parameter_name, []))
            result[parameter_name] = {
                "patterns": patterns,
                "method": "external" if patterns else "unknown",
            }
            continue

        if tuning_type == "mixed":
            patterns = _mixed_patterns(parameter_name)
            if patterns:
                method = "direct"
            elif _is_indirect_under_any_type(parameter_name):
                method = "indirect"
            else:
                patterns = [f"-{parameter_name}", f"--{parameter_name}"]
                method = "direct"
            result[parameter_name] = {"patterns": patterns, "method": method}
            continue

        type_patterns = PARAMETER_PATTERNS.get(tuning_type, {})
        if parameter_name in type_patterns:
            result[parameter_name] = {
                "patterns": list(type_patterns[parameter_name]),
                "method": "direct",
            }
        elif _is_indirect(parameter_name, tuning_type):
            result[parameter_name] = {"patterns": [], "method": "indirect"}
        else:
            canonical_name = _canonical_name(parameter_name, tuning_type)
            result[parameter_name] = (
                {
                    "patterns": list(type_patterns[canonical_name]),
                    "method": "direct",
                }
                if canonical_name
                else {"patterns": [], "method": "unknown"}
            )
    return result


def dispatch_patterns(tuning_type: str) -> list[str]:
    """Return the ordered union of patterns used to locate indirect sites."""
    seen: set[str] = set()
    result: list[str] = []
    for patterns in PARAMETER_PATTERNS.get(tuning_type, {}).values():
        for pattern in patterns:
            if pattern not in seen:
                seen.add(pattern)
                result.append(pattern)
    return result


def _is_indirect(parameter_name: str, tuning_type: str) -> bool:
    candidates = INDIRECT_PARAMETERS.get(tuning_type, [])
    return parameter_name in candidates or any(
        parameter_name.startswith(candidate + "_")
        for candidate in candidates
        if candidate != parameter_name
    )


def _is_indirect_under_any_type(parameter_name: str) -> bool:
    return any(
        _is_indirect(parameter_name, tuning_type)
        for tuning_type in INDIRECT_PARAMETERS
    )


def _canonical_name(parameter_name: str, tuning_type: str) -> str | None:
    prefix = {"openmp": "OMP_"}.get(tuning_type)
    if not prefix or not parameter_name.startswith(prefix):
        return None
    candidate = parameter_name[len(prefix) :].lower()
    return (
        candidate
        if candidate in PARAMETER_PATTERNS.get(tuning_type, {})
        else None
    )


def _mixed_patterns(parameter_name: str) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for type_patterns in PARAMETER_PATTERNS.values():
        for pattern in type_patterns.get(parameter_name, []):
            if pattern not in seen:
                seen.add(pattern)
                result.append(pattern)
    return result
