"""Concise deterministic tools exposed to LASeR's tuning agent."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from config_identity import canonicalize_config, get_config_hash
from evaluation_store import EvaluationStore
from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)


class CandidateValidationTool:
    """Check candidate membership without exposing historical rows to the LLM."""

    def __init__(
        self,
        store: EvaluationStore,
        *,
        tuning_context: Mapping[str, Any] | None,
        schema: Mapping[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.tuning_context = tuning_context or {}
        self.schema = schema

    def __call__(
        self, candidates: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        return self.validate_candidates(candidates)

    def validate_candidates(
        self, candidates: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Classify unseen, historical, and duplicate-in-batch candidates."""
        prepared: list[tuple[dict[str, Any], str]] = []
        for candidate in candidates:
            raw_config = candidate.get("parameters", candidate)
            canonical = canonicalize_config(raw_config, schema=self.schema)
            prepared.append(
                (
                    canonical,
                    get_config_hash(
                        canonical,
                        tuning_context=self.tuning_context,
                        schema=None,
                    ),
                )
            )

        first_indices: dict[str, int] = {}
        first_hashes: list[str] = []
        for index, (_, config_hash) in enumerate(prepared):
            if config_hash not in first_indices:
                first_indices[config_hash] = index
                first_hashes.append(config_hash)
        historical = self.store.lookup_many(first_hashes)

        results: list[dict[str, Any]] = []
        for index, (canonical, config_hash) in enumerate(prepared):
            result: dict[str, Any] = {
                "candidate_index": index,
                "config": canonical,
                "config_hash": config_hash,
            }
            first_index = first_indices[config_hash]
            if first_index != index:
                result.update(
                    status="duplicate_in_batch",
                    duplicate_of=first_index,
                )
            else:
                record = historical.get(config_hash)
                if record is None:
                    result["status"] = "unseen"
                elif record["status"] == "evaluated":
                    result.update(
                        status="already_evaluated",
                        previous_result=record.get("evaluation_result"),
                    )
                elif record["status"] == "failed":
                    result.update(
                        status="failed",
                        previous_result=record.get("evaluation_result"),
                        error_message=record.get("error_message"),
                    )
                else:
                    result["status"] = "reserved"
            results.append(result)

        duplicate_count = sum(
            result["status"] != "unseen" for result in results
        )
        if duplicate_count:
            logger.info(
                "event=dedup_candidates_filtered total=%d non_unseen=%d",
                len(results),
                duplicate_count,
            )
        return results

    def evaluated_count(self) -> int:
        return self.store.count_for_context(self.tuning_context)


def validate_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    store: EvaluationStore,
    tuning_context: Mapping[str, Any] | None,
    schema: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Functional interface for callers that do not retain a tool instance."""
    return CandidateValidationTool(
        store,
        tuning_context=tuning_context,
        schema=schema,
    ).validate_candidates(candidates)
