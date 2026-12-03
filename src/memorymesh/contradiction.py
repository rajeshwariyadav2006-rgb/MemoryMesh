"""Context-aware contradiction and equivalence analysis for MemoryMesh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from memorymesh.extractor import normalize_comparable_value, normalize_token
from memorymesh.models import (
    Cardinality,
    Claim,
    ContextScope,
    MemoryNode,
    TemporalRecord,
)
from memorymesh.temporal import (
    describe_temporal_overlap,
    intervals_overlap,
    is_chronologically_newer,
)


@dataclass
class ClaimComparison:
    """Detailed pairwise comparison between an incoming claim and an existing memory."""

    existing_memory: MemoryNode
    same_subject: bool
    same_attribute: bool
    same_value: bool
    same_polarity: bool
    context_relation: Literal["identical", "disjoint", "narrower", "broader", "overlapping"]
    temporal_overlap: bool
    chronology_is_newer: Optional[bool]
    semantic_similarity: float
    relation: Literal[
        "unrelated",
        "duplicate",
        "coexist_context",
        "coexist_multivalue",
        "coexist_historical",
        "update_candidate",
        "contradiction",
    ]
    explanation: str


class ContradictionEngine:
    """Evaluates whether two claims are duplicates, context-coexistent, updates, or conflicts."""

    @staticmethod
    def subjects_match(a: str, b: str) -> bool:
        na = normalize_token(a)
        nb = normalize_token(b)
        if na == nb:
            return True
        # Handle slight phrasing differences like "project alpha" vs "the project alpha"
        na_clean = na.removeprefix("the ").strip()
        nb_clean = nb.removeprefix("the ").strip()
        return na_clean == nb_clean

    @staticmethod
    def attributes_match(a: str, b: str) -> bool:
        return normalize_token(a) == normalize_token(b)

    def compare(
        self,
        incoming_claim: Claim,
        incoming_context: ContextScope,
        incoming_temporal: TemporalRecord,
        existing: MemoryNode,
        semantic_similarity: float = 0.0,
    ) -> ClaimComparison:
        """Compare incoming structured claim against an existing MemoryNode."""
        same_subj = self.subjects_match(incoming_claim.subject, existing.claim.subject)
        same_attr = self.attributes_match(incoming_claim.attribute, existing.claim.attribute)

        # Fallback: if attributes are generic ("attribute_value"/"statement") and semantic similarity is high
        if same_subj and not same_attr:
            if (
                incoming_claim.attribute in ("attribute_value", "statement")
                or existing.claim.attribute in ("attribute_value", "statement")
            ) and semantic_similarity >= 0.72:
                same_attr = True

        val_inc = normalize_comparable_value(incoming_claim.attribute, incoming_claim.value)
        val_ext = normalize_comparable_value(existing.claim.attribute, existing.claim.value)
        same_val = val_inc == val_ext
        same_pol = incoming_claim.polarity == existing.claim.polarity

        ctx_rel = incoming_context.relation_to(existing.context)
        t_overlap = intervals_overlap(incoming_temporal, existing.temporal)
        chron_newer = is_chronologically_newer(incoming_temporal, existing.temporal)

        if not (same_subj and same_attr):
            return ClaimComparison(
                existing_memory=existing,
                same_subject=same_subj,
                same_attribute=same_attr,
                same_value=same_val,
                same_polarity=same_pol,
                context_relation=ctx_rel,
                temporal_overlap=t_overlap,
                chronology_is_newer=chron_newer,
                semantic_similarity=semantic_similarity,
                relation="unrelated",
                explanation="Different entity or attribute.",
            )

        # Same (subject, attribute)
        # 1. Exact/semantic duplicate in identical context & overlapping/same timeframe
        if same_val and same_pol:
            if ctx_rel == "identical" and t_overlap:
                return ClaimComparison(
                    existing_memory=existing,
                    same_subject=True,
                    same_attribute=True,
                    same_value=True,
                    same_polarity=True,
                    context_relation=ctx_rel,
                    temporal_overlap=t_overlap,
                    chronology_is_newer=chron_newer,
                    semantic_similarity=semantic_similarity,
                    relation="duplicate",
                    explanation=(
                        f"Identical value '{existing.claim.value}' for "
                        f"({existing.claim.subject}, {existing.claim.attribute}) in {ctx_rel} context."
                    ),
                )
            if ctx_rel in ("disjoint", "narrower", "broader", "overlapping"):
                return ClaimComparison(
                    existing_memory=existing,
                    same_subject=True,
                    same_attribute=True,
                    same_value=True,
                    same_polarity=True,
                    context_relation=ctx_rel,
                    temporal_overlap=t_overlap,
                    chronology_is_newer=chron_newer,
                    semantic_similarity=semantic_similarity,
                    relation="coexist_context",
                    explanation=(
                        f"Same value across {ctx_rel} context scopes "
                        f"(existing={existing.context.label()}, incoming={incoming_context.label()})."
                    ),
                )
            return ClaimComparison(
                existing_memory=existing,
                same_subject=True,
                same_attribute=True,
                same_value=True,
                same_polarity=True,
                context_relation=ctx_rel,
                temporal_overlap=t_overlap,
                chronology_is_newer=chron_newer,
                semantic_similarity=semantic_similarity,
                relation="coexist_historical",
                explanation="Same value in disjoint temporal validity period.",
            )

        # 2. Different values or opposite polarity -> check context scope first!
        if ctx_rel in ("disjoint", "narrower", "broader"):
            return ClaimComparison(
                existing_memory=existing,
                same_subject=True,
                same_attribute=True,
                same_value=same_val,
                same_polarity=same_pol,
                context_relation=ctx_rel,
                temporal_overlap=t_overlap,
                chronology_is_newer=chron_newer,
                semantic_similarity=semantic_similarity,
                relation="coexist_context",
                explanation=(
                    f"Context scopes are {ctx_rel}: existing applies to [{existing.context.label()}], "
                    f"incoming applies to [{incoming_context.label()}]."
                ),
            )

        # 3. Multi-valued attributes coexist unless polarity directly opposes same value
        if (
            incoming_claim.cardinality == Cardinality.MULTI_VALUED
            and existing.claim.cardinality == Cardinality.MULTI_VALUED
            and not same_val
        ):
            return ClaimComparison(
                existing_memory=existing,
                same_subject=True,
                same_attribute=True,
                same_value=False,
                same_polarity=same_pol,
                context_relation=ctx_rel,
                temporal_overlap=t_overlap,
                chronology_is_newer=chron_newer,
                semantic_similarity=semantic_similarity,
                relation="coexist_multivalue",
                explanation=(
                    f"Attribute '{incoming_claim.attribute}' is multi-valued; "
                    f"'{incoming_claim.value}' coexists with '{existing.claim.value}'."
                ),
            )

        # 4. Out-of-order / disjoint historical record
        if not t_overlap:
            if chron_newer is False:
                return ClaimComparison(
                    existing_memory=existing,
                    same_subject=True,
                    same_attribute=True,
                    same_value=same_val,
                    same_polarity=same_pol,
                    context_relation=ctx_rel,
                    temporal_overlap=False,
                    chronology_is_newer=False,
                    semantic_similarity=semantic_similarity,
                    relation="coexist_historical",
                    explanation=(
                        "Incoming fact describes an earlier non-overlapping historical window "
                        f"({describe_temporal_overlap(incoming_temporal, existing.temporal)})"
                    ),
                )
            return ClaimComparison(
                existing_memory=existing,
                same_subject=True,
                same_attribute=True,
                same_value=same_val,
                same_polarity=same_pol,
                context_relation=ctx_rel,
                temporal_overlap=False,
                chronology_is_newer=chron_newer,
                semantic_similarity=semantic_similarity,
                relation="update_candidate",
                explanation=(
                    "Incoming fact starts after existing memory's validity window ended."
                ),
            )

        # 5. Overlapping valid-time & compatible context, incompatible value/polarity
        if incoming_claim.is_transition or chron_newer is True:
            return ClaimComparison(
                existing_memory=existing,
                same_subject=True,
                same_attribute=True,
                same_value=same_val,
                same_polarity=same_pol,
                context_relation=ctx_rel,
                temporal_overlap=t_overlap,
                chronology_is_newer=chron_newer,
                semantic_similarity=semantic_similarity,
                relation="update_candidate",
                explanation=(
                    f"Transition/newer update detected for ({existing.claim.subject}, {existing.claim.attribute}): "
                    f"'{existing.claim.value}' -> '{incoming_claim.value}'."
                ),
            )

        return ClaimComparison(
            existing_memory=existing,
            same_subject=True,
            same_attribute=True,
            same_value=same_val,
            same_polarity=same_pol,
            context_relation=ctx_rel,
            temporal_overlap=t_overlap,
            chronology_is_newer=chron_newer,
            semantic_similarity=semantic_similarity,
            relation="contradiction",
            explanation=(
                f"Incompatible claims overlap in context [{incoming_context.label()}] and valid time: "
                f"existing='{existing.claim.value}' vs incoming='{incoming_claim.value}'. "
                f"{describe_temporal_overlap(incoming_temporal, existing.temporal)}"
            ),
        )

    @staticmethod
    def assess_severity(
        incoming_reliability: float,
        existing: MemoryNode,
        context: ContextScope,
    ) -> Literal["low", "medium", "high", "critical"]:
        env = context.normalized_attributes().get("environment", "")
        if env == "production" and existing.provenance.source_reliability >= 0.85:
            return "critical"
        if existing.provenance.source_reliability >= 0.80 and incoming_reliability >= 0.70:
            return "high"
        if incoming_reliability >= 0.50:
            return "medium"
        return "low"
