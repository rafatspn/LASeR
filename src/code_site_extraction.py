"""Deterministic tuning-parameter code-site extraction for LaSER.

The extraction pass is intentionally local and LLM-free.  It searches source
using tuning-framework patterns, expands each match by 10 lines before and 20
after, clips the range to its enclosing function, gathers AST calls/types,
merges overlapping or adjacent ranges, and groups noisy result sets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from code_site_patterns import dispatch_patterns, get_patterns_for_config
from source_parser import (
    FunctionChunk,
    ParsedFile,
    TypeDef,
    extract_functions,
    extract_type_definitions,
    parse_all_sources,
    parse_source_file,
)


_LASER_ROOT = Path(__file__).resolve().parent.parent
_CONTEXT_BEFORE = 10
_CONTEXT_AFTER = 20
_GROUP_THRESHOLD = 10


@dataclass
class CodeSite:
    file: str
    start_line: int
    end_line: int
    line_count: int
    matched_pattern: str
    source_code: str
    calls: list[str] = field(default_factory=list)
    types_used: list[str] = field(default_factory=list)
    enclosing_function: str = ""


def extract_code_sites(
    app_config: dict[str, Any],
    source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Extract a parameter-indexed site map from a LaSER application config."""
    kernel = _validate_config(app_config)
    parameter_names = list(kernel["tuning_parameters"])

    try:
        source_paths = _resolve_source_paths(
            kernel["source"]["file"],
            Path(source_root or _LASER_ROOT),
        )
    except FileNotFoundError:
        result = {
            name: {
                "sites": [],
                "total_lines": 0,
                "extraction_method": "unknown",
            }
            for name in parameter_names
        }
        result["_shared_types"] = []
        result["_site_param_map"] = {}
        return result

    configured_language = kernel["tuning"].get("language", "c")
    parser_language = "c" if configured_language == "fortran" else configured_language
    parsed_files: list[ParsedFile] = []
    for source_path in source_paths:
        if Path(source_path).is_dir():
            parsed_files.extend(parse_all_sources(source_path, parser_language))
        else:
            parsed_files.append(parse_source_file(source_path, parser_language))

    parsed_file_index = {parsed_file.path: parsed_file for parsed_file in parsed_files}
    function_chunks = [
        chunk
        for parsed_file in parsed_files
        for chunk in extract_functions(parsed_file)
    ]
    pattern_lookup = get_patterns_for_config(app_config)
    indirect_patterns = dispatch_patterns(kernel["tuning"]["type"])
    result: dict[str, Any] = {}

    for parameter_name in parameter_names:
        pattern_info = pattern_lookup.get(
            parameter_name,
            {"patterns": [], "method": "unknown"},
        )
        method = pattern_info["method"]
        if method == "direct":
            patterns = pattern_info["patterns"]
        elif method == "indirect":
            patterns = indirect_patterns
        elif method in ("external", "unknown"):
            result[parameter_name] = {
                "sites": [],
                "total_lines": 0,
                "extraction_method": method,
            }
            continue
        else:
            result[parameter_name] = {
                "sites": [],
                "total_lines": 0,
                "extraction_method": "unknown",
            }
            continue

        raw_sites: list[CodeSite] = []
        for parsed_file in parsed_files:
            file_chunks = [
                chunk for chunk in function_chunks if chunk.file == parsed_file.path
            ]
            raw_sites.extend(
                _grep_and_extract(parsed_file, file_chunks, patterns)
            )
        sites = group_similar_sites(
            merge_overlapping_sites(raw_sites, parsed_file_index)
        )
        result[parameter_name] = {
            "sites": sites,
            "total_lines": sum(site.line_count for site in sites),
            "extraction_method": method,
        }

    result["_shared_types"] = collect_type_dependencies(result, parsed_files)
    result["_site_param_map"] = build_site_parameter_map(result)
    return result


def merge_overlapping_sites(
    sites: list[CodeSite],
    parsed_file_index: Optional[dict[str, ParsedFile]] = None,
) -> list[CodeSite]:
    if not sites:
        return []

    sites_by_file: dict[str, list[CodeSite]] = {}
    for site in sites:
        sites_by_file.setdefault(site.file, []).append(site)

    result: list[CodeSite] = []
    for filename, file_sites in sites_by_file.items():
        ordered_sites = sorted(
            file_sites,
            key=lambda site: (site.start_line, site.end_line),
        )
        parsed_file = parsed_file_index.get(filename) if parsed_file_index else None
        merged = [ordered_sites[0]]
        for next_site in ordered_sites[1:]:
            if next_site.start_line <= merged[-1].end_line + 1:
                merged[-1] = _merge_two_sites(merged[-1], next_site, parsed_file)
            else:
                merged.append(next_site)
        result.extend(merged)
    return result


def group_similar_sites(
    sites: list[CodeSite],
    max_representatives: int = 5,
) -> list[CodeSite]:
    if len(sites) <= _GROUP_THRESHOLD:
        return sites

    sites_by_function: dict[str, list[CodeSite]] = {}
    for site in sites:
        sites_by_function.setdefault(
            site.enclosing_function or "<top-level>", []
        ).append(site)

    groups = list(sites_by_function.values())
    representatives: list[CodeSite] = []
    round_index = 0
    while len(representatives) < max_representatives:
        advanced = False
        for group in groups:
            if round_index < len(group):
                representatives.append(group[round_index])
                advanced = True
                if len(representatives) >= max_representatives:
                    break
        if not advanced:
            break
        round_index += 1
    return representatives[:max_representatives]


def build_site_parameter_map(
    parameter_sites: dict[str, Any],
) -> dict[tuple[str, int, int], list[str]]:
    result: dict[tuple[str, int, int], list[str]] = {}
    for parameter_name, parameter_data in parameter_sites.items():
        if parameter_name.startswith("_") or not isinstance(parameter_data, dict):
            continue
        for site in parameter_data.get("sites", []):
            key = (site.file, site.start_line, site.end_line)
            result.setdefault(key, []).append(parameter_name)
    return result


def collect_type_dependencies(
    parameter_sites: dict[str, Any],
    parsed_files: list[ParsedFile],
) -> list[TypeDef]:
    type_names: set[str] = set()
    for parameter_name, parameter_data in parameter_sites.items():
        if parameter_name.startswith("_") or not isinstance(parameter_data, dict):
            continue
        for site in parameter_data.get("sites", []):
            type_names.update(site.types_used)

    definitions: list[TypeDef] = []
    seen_names: set[str] = set()
    for parsed_file in parsed_files:
        for definition in extract_type_definitions(parsed_file):
            if definition.name in type_names and definition.name not in seen_names:
                definitions.append(definition)
                seen_names.add(definition.name)
    return definitions


def _validate_config(app_config: dict[str, Any]) -> dict[str, Any]:
    kernel = app_config.get("kernel")
    if not isinstance(kernel, dict):
        raise ValueError("Application config must contain a 'kernel' mapping")
    source = kernel.get("source")
    if not isinstance(source, dict) or not source.get("file"):
        raise ValueError("Application config must define kernel.source.file")
    tuning = kernel.get("tuning")
    if not isinstance(tuning, dict) or not tuning.get("type"):
        raise ValueError("Application config must define kernel.tuning.type")
    if not isinstance(kernel.get("tuning_parameters"), dict):
        raise ValueError("Application config must define kernel.tuning_parameters")
    return kernel


def _resolve_source_paths(raw_paths: Any, source_root: Path) -> list[str]:
    paths = raw_paths if isinstance(raw_paths, list) else [raw_paths]
    return [_resolve_source_path(str(raw_path), source_root) for raw_path in paths]


def _resolve_source_path(raw_path: str, source_root: Path) -> str:
    path = Path(raw_path)
    candidates = (
        [path]
        if path.is_absolute()
        else [source_root / path, _LASER_ROOT / path, Path(os.getcwd()) / path]
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    raise FileNotFoundError(f"Cannot locate kernel source: {raw_path!r}")


def _grep_and_extract(
    parsed_file: ParsedFile,
    function_chunks: list[FunctionChunk],
    patterns: list[str],
) -> list[CodeSite]:
    if not patterns:
        return []
    sites: list[CodeSite] = []
    for line_index, line_text in enumerate(parsed_file.lines):
        for pattern in patterns:
            if pattern in line_text:
                sites.append(
                    _build_site(
                        parsed_file,
                        function_chunks,
                        line_index + 1,
                        pattern,
                    )
                )
                break
    return sites


def _build_site(
    parsed_file: ParsedFile,
    function_chunks: list[FunctionChunk],
    match_line: int,
    matched_pattern: str,
) -> CodeSite:
    start_line = max(1, match_line - _CONTEXT_BEFORE)
    end_line = min(len(parsed_file.lines), match_line + _CONTEXT_AFTER)
    enclosing_function = _find_enclosing_function(function_chunks, match_line)
    if enclosing_function:
        start_line = max(start_line, enclosing_function.start_line)
        end_line = min(end_line, enclosing_function.end_line)

    calls, types_used = _collect_in_range(parsed_file, start_line, end_line)
    return CodeSite(
        file=parsed_file.path,
        start_line=start_line,
        end_line=end_line,
        line_count=end_line - start_line + 1,
        matched_pattern=matched_pattern,
        source_code="\n".join(parsed_file.lines[start_line - 1 : end_line]),
        calls=calls,
        types_used=types_used,
        enclosing_function=(
            enclosing_function.function_name if enclosing_function else ""
        ),
    )


def _find_enclosing_function(
    function_chunks: list[FunctionChunk],
    line: int,
) -> Optional[FunctionChunk]:
    matching_chunks = [
        chunk
        for chunk in function_chunks
        if chunk.start_line <= line <= chunk.end_line
    ]
    return min(matching_chunks, key=lambda chunk: chunk.line_count, default=None)


def _collect_in_range(
    parsed_file: ParsedFile,
    start_line: int,
    end_line: int,
) -> tuple[list[str], list[str]]:
    calls: set[str] = set()
    types: set[str] = set()
    first_row = start_line - 1
    last_row = end_line - 1

    def in_range(node: Any) -> bool:
        return first_row <= node.start_point.row <= last_row

    def walk(node: Any) -> None:
        if node.start_point.row > last_row:
            return
        if node.type == "call_expression" and in_range(node) and node.children:
            raw_name = node.children[0].text
            if raw_name:
                name = raw_name.decode("utf-8", errors="replace").strip()
                if name:
                    calls.add(name)
        if node.type in ("type_identifier", "primitive_type") and in_range(node):
            raw_type = node.text
            if raw_type:
                type_name = raw_type.decode("utf-8", errors="replace")
                if type_name and type_name != "void":
                    types.add(type_name)
        for child in node.children:
            walk(child)

    walk(parsed_file.tree.root_node)
    return sorted(calls), sorted(types)


def _merge_two_sites(
    first: CodeSite,
    second: CodeSite,
    parsed_file: Optional[ParsedFile],
) -> CodeSite:
    start_line = min(first.start_line, second.start_line)
    end_line = max(first.end_line, second.end_line)
    if parsed_file:
        source_code = "\n".join(parsed_file.lines[start_line - 1 : end_line])
        calls, types_used = _collect_in_range(parsed_file, start_line, end_line)
    else:
        source_code = first.source_code + "\n\n" + second.source_code
        calls = sorted(set(first.calls) | set(second.calls))
        types_used = sorted(set(first.types_used) | set(second.types_used))
    return CodeSite(
        file=first.file,
        start_line=start_line,
        end_line=end_line,
        line_count=end_line - start_line + 1,
        matched_pattern=first.matched_pattern,
        source_code=source_code,
        calls=calls,
        types_used=types_used,
        enclosing_function=(
            first.enclosing_function or second.enclosing_function
        ),
    )
