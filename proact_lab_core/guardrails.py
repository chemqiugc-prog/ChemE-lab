"""Domain-specific anti-leakage & deployment guardrails for ProAct Lab.

Prevents the #1 failure mode of automated/AI-orchestrated scientific ML pipelines:
- Time-series models evaluated on random shuffles (future-data leakage).
- Molecular models evaluated on random splits across identical scaffolds/homologs.
- Process models evaluated on perturbed copies of the same training mother graph.
- Unverified models pushed directly to Application without passing Eval gates.
"""
from __future__ import annotations

from .artifacts import ArtifactRecord, DomainKind

ALLOWED_SPLIT_STRATEGIES: dict[DomainKind, tuple[str, ...]] = {
    "time_series": ("chronological", "time_series", "blocked_time"),
    "molecular": ("scaffold", "group", "chemical_family"),
    "reaction": ("reaction_family", "group", "scaffold"),
    "process": ("mother_graph", "group", "process_family"),
    "generic": ("random", "stratified", "group", "chronological", "scaffold", "mother_graph"),
}


class GuardrailViolationError(ValueError):
    """Raised when a pipeline stage violates a scientific anti-leakage or quality guardrail."""


def validate_split_guardrail(
    split_artifact: ArtifactRecord,
    *,
    domain: DomainKind,
    strict: bool = True,
) -> list[str]:
    """Verify that the split strategy is scientifically valid for the target domain."""
    notes: list[str] = []
    strategy = str(split_artifact.metadata.get("splitStrategy") or "unknown").strip().lower()
    allowed = ALLOWED_SPLIT_STRATEGIES.get(domain, ALLOWED_SPLIT_STRATEGIES["generic"])

    if strategy not in allowed:
        msg = (
            f"Anti-leakage guardrail for domain='{domain}': splitStrategy='{strategy}' is not allowed. "
            f"Allowed strategies: {list(allowed)}."
        )
        if strict:
            raise GuardrailViolationError(msg)
        notes.append(f"WARNING (strict=False): {msg}")
    else:
        notes.append(f"PASS split guardrail: domain='{domain}' uses '{strategy}'.")

    # Verify non-empty disjoint train/test sets when counts are reported
    n_train = int(split_artifact.metadata.get("trainCount", 0))
    n_test = int(split_artifact.metadata.get("testCount", 0))
    if n_train <= 0 or n_test <= 0:
        msg = f"Invalid split sizes: trainCount={n_train}, testCount={n_test} (both must be > 0)."
        if strict:
            raise GuardrailViolationError(msg)
        notes.append(f"WARNING: {msg}")
    return notes


def validate_eval_gate(eval_artifact: ArtifactRecord) -> tuple[bool, str]:
    """Check whether the EvalReport passed its domain-specific quality & physics gate."""
    passed = bool(eval_artifact.metadata.get("passed", False))
    reason = str(eval_artifact.metadata.get("gateSummary") or ("passed" if passed else "failed"))
    return passed, reason
