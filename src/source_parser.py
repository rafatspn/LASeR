"""Tree-sitter parsing primitives used by LaSER's code-site extractor.

This is a LaSER-owned implementation.  It parses C/C++ source files, identifies
function boundaries, and gathers type definitions needed by extracted sites.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from tree_sitter import Language, Node, Parser, Tree

import tree_sitter_c
import tree_sitter_cpp


_C_LANGUAGE = Language(tree_sitter_c.language())
_CPP_LANGUAGE = Language(tree_sitter_cpp.language())
_LANGUAGES = {
    ".c": (_C_LANGUAGE, "c"),
    ".h": (_CPP_LANGUAGE, "c++"),
    ".cc": (_CPP_LANGUAGE, "c++"),
    ".cpp": (_CPP_LANGUAGE, "c++"),
    ".cxx": (_CPP_LANGUAGE, "c++"),
    ".hpp": (_CPP_LANGUAGE, "c++"),
    ".hxx": (_CPP_LANGUAGE, "c++"),
}
_CONTAINERS = frozenset(
    {
        "translation_unit",
        "namespace_definition",
        "declaration_list",
        "linkage_specification",
        "struct_specifier",
        "class_specifier",
        "field_declaration_list",
    }
)
_TYPE_DEFINITIONS = frozenset(
    {"struct_specifier", "class_specifier", "enum_specifier", "type_definition"}
)


@dataclass
class ParsedFile:
    path: str
    language: str
    tree: Tree
    source: bytes
    lines: list[str]


@dataclass
class FunctionChunk:
    function_name: str
    file: str
    start_line: int
    end_line: int
    line_count: int
    source_code: str
    calls: list[str] = field(default_factory=list)
    types_used: list[str] = field(default_factory=list)


@dataclass
class TypeDef:
    name: str
    file: str
    source_code: str
    start_line: int
    end_line: int


def parse_source_file(filepath: str, language: Optional[str] = None) -> ParsedFile:
    path = Path(filepath).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {filepath}")

    source = path.read_bytes()
    parser_language, language_name = _resolve_language(path, language)
    parser = Parser(parser_language)
    return ParsedFile(
        path=str(path),
        language=language_name,
        tree=parser.parse(source),
        source=source,
        lines=source.decode("utf-8", errors="replace").splitlines(),
    )


def parse_all_sources(
    source_directory: str,
    language: Optional[str] = None,
) -> list[ParsedFile]:
    root = Path(source_directory).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {source_directory}")

    extensions = _extensions_for_language(language)
    parsed_files: list[ParsedFile] = []
    for directory, _subdirectories, filenames in os.walk(root):
        for filename in sorted(filenames):
            if Path(filename).suffix.lower() not in extensions:
                continue
            try:
                parsed_files.append(parse_source_file(str(Path(directory) / filename)))
            except Exception:
                # Match the scanner's behavior for unparseable files in a tree.
                continue
    return parsed_files


def extract_functions(parsed_file: ParsedFile) -> list[FunctionChunk]:
    chunks: list[FunctionChunk] = []
    for span_node, definition in _collect_function_nodes(parsed_file.tree.root_node):
        body = _direct_child(definition, "compound_statement")
        start_line = span_node.start_point.row + 1
        end_line = span_node.end_point.row + 1
        chunks.append(
            FunctionChunk(
                function_name=_function_name(definition),
                file=parsed_file.path,
                start_line=start_line,
                end_line=end_line,
                line_count=end_line - start_line + 1,
                source_code=_text(span_node),
                calls=_collect_calls(body) if body else [],
                types_used=_collect_types(definition),
            )
        )
    return chunks


def extract_type_definitions(parsed_file: ParsedFile) -> list[TypeDef]:
    definitions: list[TypeDef] = []

    def walk(node: Node) -> None:
        if node.type in _TYPE_DEFINITIONS:
            name = _type_name(node)
            if name:
                definitions.append(
                    TypeDef(
                        name=name,
                        file=parsed_file.path,
                        source_code=_text(node),
                        start_line=node.start_point.row + 1,
                        end_line=node.end_point.row + 1,
                    )
                )
            return
        if node.type in _CONTAINERS:
            for child in node.children:
                walk(child)

    walk(parsed_file.tree.root_node)
    return definitions


def _resolve_language(path: Path, override: Optional[str]):
    if override is not None:
        normalized = override.lower().strip()
        if normalized in ("c++", "cpp", "cxx"):
            return _CPP_LANGUAGE, "c++"
        if normalized == "c":
            return _C_LANGUAGE, "c"
        raise ValueError(f"Unsupported language override: {override!r}")
    try:
        return _LANGUAGES[path.suffix.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unrecognized source extension {path.suffix!r}; provide language='c' "
            "or language='c++'"
        ) from exc


def _extensions_for_language(language: Optional[str]) -> frozenset[str]:
    if language is None:
        return frozenset(_LANGUAGES)
    normalized = language.lower().strip()
    if normalized in ("c++", "cpp", "cxx"):
        return frozenset({".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx"})
    if normalized == "c":
        return frozenset({".c", ".h"})
    raise ValueError(f"Unsupported language: {language!r}")


def _collect_function_nodes(root: Node) -> list[tuple[Node, Node]]:
    results: list[tuple[Node, Node]] = []

    def walk(node: Node) -> None:
        if node.type == "template_declaration":
            for child in node.children:
                if child.type == "function_definition":
                    results.append((node, child))
                    return
                if child.type == "template_declaration":
                    previous_count = len(results)
                    walk(child)
                    for index in range(previous_count, len(results)):
                        results[index] = (node, results[index][1])
                    return
            return
        if node.type == "function_definition":
            results.append((node, node))
            return
        if node.type in _CONTAINERS:
            for child in node.children:
                walk(child)

    walk(root)
    return results


def _direct_child(node: Node, node_type: str) -> Optional[Node]:
    return next((child for child in node.children if child.type == node_type), None)


def _descendant(node: Node, node_type: str) -> Optional[Node]:
    queue = list(node.children)
    while queue:
        current = queue.pop(0)
        if current.type == node_type:
            return current
        queue.extend(current.children)
    return None


def _text(node: Node) -> str:
    return node.text.decode("utf-8", errors="replace") if node.text else ""


def _function_name(definition: Node) -> str:
    declarator = _function_declarator(definition)
    if declarator is None or not declarator.children:
        return "<anonymous>"
    text = _text(declarator.children[0])
    return text or "<anonymous>"


def _function_declarator(node: Node) -> Optional[Node]:
    wrappers = {
        "pointer_declarator",
        "reference_declarator",
        "abstract_pointer_declarator",
        "abstract_reference_declarator",
    }
    for child in node.children:
        if child.type == "compound_statement":
            continue
        if child.type == "function_declarator":
            return child
        if child.type in wrappers:
            result = _function_declarator(child)
            if result:
                return result
    return None


def _collect_calls(node: Node) -> list[str]:
    calls: set[str] = set()

    def walk(current: Node) -> None:
        if current.type == "call_expression" and current.children:
            name = _text(current.children[0]).strip()
            if name:
                calls.add(name)
        for child in current.children:
            walk(child)

    walk(node)
    return sorted(calls)


def _collect_types(node: Node) -> list[str]:
    types: set[str] = set()

    def walk(current: Node) -> None:
        if current.type in ("type_identifier", "primitive_type"):
            name = _text(current)
            if name and name != "void":
                types.add(name)
        for child in current.children:
            walk(child)

    walk(node)
    return sorted(types)


def _type_name(node: Node) -> Optional[str]:
    if node.type in ("struct_specifier", "class_specifier", "enum_specifier"):
        child = next(
            (item for item in node.children if item.type == "type_identifier"),
            None,
        )
        return _text(child) if child else None
    if node.type == "type_definition":
        identifiers = [
            item for item in node.children if item.type == "type_identifier"
        ]
        if identifiers:
            return _text(identifiers[-1])
        for child in node.children:
            if child.type in ("pointer_declarator", "abstract_pointer_declarator"):
                identifier = _descendant(child, "type_identifier")
                if identifier:
                    return _text(identifier)
    return None
