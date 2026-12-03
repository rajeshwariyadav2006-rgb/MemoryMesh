"""Hybrid AI Fact Extractor combining Ollama (Qwen 2.5 1.5B) and deterministic NLP rules."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import requests

from memorymesh.logging_utils import get_logger
from memorymesh.models import Cardinality, Claim, ContextScope, DependencySpec

logger = get_logger(__name__)

# Canonical value synonyms for normalization
VALUE_SYNONYMS: dict[str, str] = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "pg": "postgresql",
    "mongo": "mongodb",
    "k8s": "kubernetes",
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "prod": "production",
    "prd": "production",
    "dev": "development",
    "stg": "staging",
    "qa": "testing",
    "test": "testing",
    "gcp": "google cloud",
    "aws": "amazon web services",
    "ms azure": "azure",
}

SINGLE_VALUED_ATTRIBUTES: set[str] = {
    "python_version",
    "nodejs_version",
    "java_version",
    "database",
    "cache",
    "cloud_provider",
    "framework",
    "operating_system",
    "owner",
    "lead",
    "status",
    "location",
    "port",
    "budget",
    "role",
    "version",
    "replica_count",
    "schedule",
    "sla",
    "language",
    "region",
    "email",
    "tier",
    "policy",
    "authentication",
    "deployment_target",
}

MULTI_VALUED_ATTRIBUTES: set[str] = {
    "dependency",
    "supports_feature",
    "tag",
    "skill",
    "member",
    "integration",
    "endpoint",
    "note",
}

UNCERTAINTY_PHRASES: tuple[str, ...] = (
    "maybe",
    "might",
    "possibly",
    "probably",
    "perhaps",
    "rumor",
    "rumour",
    "heard that",
    "i think",
    "not sure",
    "unclear",
    "reportedly",
    "allegedly",
    "could be",
    "unconfirmed",
    "supposedly",
    "uncertain",
    "guessing",
)

TRANSITION_PATTERNS: tuple[str, ...] = (
    r"\bmigrat(?:ed|e|ing)\b",
    r"\bupgrad(?:ed|e|ing)\b",
    r"\bdowngrad(?:ed|e|ing)\b",
    r"\bswitch(?:ed|es|ing)?\b",
    r"\bchang(?:ed|es|ing)\b",
    r"\breplac(?:ed|es|ing)\b",
    r"\bmov(?:ed|es|ing)\b",
    r"\bupdat(?:ed|es|ing)\b",
    r"\btransition(?:ed|ing)?\b",
    r"\bnow uses?\b",
    r"\bnow runs?\b",
    r"\bhas been changed\b",
    r"\bno longer uses?\b",
)

CONTEXT_ENV_MAP: dict[str, str] = {
    "prod": "production",
    "production": "production",
    "staging": "staging",
    "stage": "staging",
    "test": "testing",
    "testing": "testing",
    "qa": "testing",
    "dev": "development",
    "development": "development",
    "local": "local",
    "sandbox": "sandbox",
}


def normalize_token(value: str) -> str:
    """Normalize entity/attribute/value strings cleanly for comparison."""
    cleaned = re.sub(r"\s+", " ", value.strip().lower())
    cleaned = cleaned.strip(".,;:!?\"'()")
    return VALUE_SYNONYMS.get(cleaned, cleaned)


def normalize_comparable_value(attribute: str, value: str) -> str:
    """Normalize a claim value according to its attribute semantics."""
    val = value.strip()
    low = re.sub(r"\s+", " ", val.lower()).strip(".,;:!?\"'()")

    if attribute in ("python_version", "nodejs_version", "java_version", "version"):
        low = re.sub(r"^(python|node\.?js|node|java|v)\s*", "", low)
        low = low.lstrip("v")
        return low.strip()

    # Currency shorthand like $50k or 50k -> 50000
    k_match = re.fullmatch(r"\$?\s*(\d+(?:\.\d+)?)\s*k", low)
    if k_match:
        num = float(k_match.group(1)) * 1000
        return f"${int(num):,}" if "$" in low else str(int(num))

    num_match = re.fullmatch(r"\$\s*([\d,]+)", low)
    if num_match:
        return f"${num_match.group(1)}"

    return VALUE_SYNONYMS.get(low, low)


class FactExtractor:
    """Extracts structured Claim, ContextScope, and DependencySpec from natural language."""

    def __init__(
        self,
        use_ollama: bool = True,
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "qwen2.5:1.5b",
        ollama_timeout: float = 8.0,
    ) -> None:
        self.use_ollama = use_ollama
        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_model = ollama_model
        self.ollama_timeout = ollama_timeout

    def ollama_available(self) -> bool:
        """Check whether local Ollama daemon is reachable (fast localhost probe)."""
        if not self.use_ollama:
            return False
        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=0.35)
            return resp.status_code == 200
        except Exception:
            return False

    def extract(
        self,
        text: str,
        explicit_context: Optional[dict[str, str]] = None,
        explicit_tags: Optional[list[str]] = None,
    ) -> tuple[Claim, ContextScope]:
        """Extract structured Claim and merged ContextScope using hybrid reasoning."""
        rule_claim, rule_ctx = self._extract_deterministic(
            text, explicit_context=explicit_context, explicit_tags=explicit_tags
        )

        if self.use_ollama:
            llm_payload = self._try_ollama_extract(text)
            if llm_payload is not None:
                fused_claim, fused_ctx = self._fuse_llm_and_rules(
                    text, llm_payload, rule_claim, rule_ctx
                )
                return fused_claim, fused_ctx

        return rule_claim, rule_ctx

    def _try_ollama_extract(self, text: str) -> Optional[dict[str, Any]]:
        """Query local Ollama (Qwen 2.5 1.5B) for structured JSON extraction."""
        prompt = (
            "Extract one structured fact from the sentence below as strict JSON with keys:\n"
            '{"subject": str, "attribute": str, "value": str, "is_transition": bool, '
            '"previous_value": str|null, "context": dict[str,str], '
            '"depends_on": str|null, "uncertainty": bool, "reason": str|null}.\n'
            f"Sentence: {text}\nJSON:"
        )
        try:
            resp = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0, "num_predict": 220},
                },
                timeout=self.ollama_timeout,
            )
            if resp.status_code != 200:
                return None
            raw = resp.json().get("response", "").strip()
            if not raw:
                return None
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("subject") and parsed.get("value"):
                return parsed
        except Exception as exc:
            logger.debug("Ollama extraction skipped (%s)", exc)
        return None

    def _fuse_llm_and_rules(
        self,
        text: str,
        llm: dict[str, Any],
        rule_claim: Claim,
        rule_ctx: ContextScope,
    ) -> tuple[Claim, ContextScope]:
        """Combine Ollama output with deterministic safeguards (never blindly trust LLM)."""
        # Prefer deterministic extraction when rule confidence is already high (>= 0.85),
        # and enrich missing fields (like reason/event/subject) from Ollama when useful.
        if rule_claim.extraction_confidence >= 0.85:
            reason = rule_claim.reason or (
                str(llm.get("reason")).strip() if llm.get("reason") else None
            )
            claim = rule_claim.model_copy(
                update={
                    "reason": reason,
                    "extraction_method": f"hybrid({self.ollama_model}+rules)",
                }
            )
        else:
            subj = str(llm.get("subject") or rule_claim.subject).strip()
            attr = self._canonicalize_attribute(
                str(llm.get("attribute") or rule_claim.attribute), text
            )
            val = str(llm.get("value") or rule_claim.value).strip()
            claim = rule_claim.model_copy(
                update={
                    "subject": subj,
                    "attribute": attr,
                    "value": val,
                    "raw_value": val,
                    "is_transition": rule_claim.is_transition or bool(llm.get("is_transition")),
                    "previous_value": rule_claim.previous_value or llm.get("previous_value"),
                    "reason": rule_claim.reason or llm.get("reason"),
                    "extraction_method": f"hybrid({self.ollama_model}+rules)",
                    "extraction_confidence": max(rule_claim.extraction_confidence, 0.78),
                }
            )

        merged_attrs = dict(rule_ctx.attributes)
        llm_ctx = llm.get("context")
        if isinstance(llm_ctx, dict):
            for k, v in llm_ctx.items():
                if v and str(v).strip() and k.lower() not in merged_attrs:
                    merged_attrs[str(k).strip().lower()] = str(v).strip().lower()

        return claim, ContextScope(attributes=merged_attrs, tags=rule_ctx.tags)

    def _extract_deterministic(
        self,
        text: str,
        explicit_context: Optional[dict[str, str]] = None,
        explicit_tags: Optional[list[str]] = None,
    ) -> tuple[Claim, ContextScope]:
        cleaned = re.sub(r"\s+", " ", text.strip())
        lower = cleaned.lower()

        # 1. Extract context phrases from text + merge explicit context
        extracted_ctx, body = self._extract_context_from_text(cleaned)
        merged_ctx: dict[str, str] = dict(extracted_ctx)
        if explicit_context:
            for k, v in explicit_context.items():
                if v is not None and str(v).strip():
                    merged_ctx[k.strip().lower()] = str(v).strip().lower()
        ctx_scope = ContextScope(attributes=merged_ctx, tags=list(explicit_tags or []))

        # 2. Detect uncertainty markers & polarity
        uncertainty_hits = [p for p in UNCERTAINTY_PHRASES if re.search(rf"\b{re.escape(p)}\b", lower)]
        # Strip leading hedging phrases for cleaner subject/value parsing
        parse_body = re.sub(
            r"^(?:i heard(?: that)?|rumor(?: has it)?(?: that)?|reportedly|allegedly|maybe|perhaps|possibly|probably|i think(?: that)?|unconfirmed[:\s]*)\s+",
            "",
            body,
            flags=re.IGNORECASE,
        ).strip()

        polarity: str = "positive"
        if re.search(r"\b(?:does not|doesn't|do not|don't|is not|isn't|no longer|never)\b", parse_body, re.IGNORECASE):
            # "no longer uses X" might be a negative or transition; check if replacement follows
            if not re.search(r"\b(?:to|with|instead)\b", parse_body, re.IGNORECASE):
                polarity = "negative"

        # 3. Extract reason/cause clause ("because ...", "due to ...")
        reason: Optional[str] = None
        reason_match = re.search(r"\b(?:because|due to|for)\s+(.+)$", parse_body, re.IGNORECASE)
        if reason_match and reason_match.group(1).strip():
            # Only treat "for <reason>" as reason if it's clearly explanatory like "for performance/security/compliance"
            conj = reason_match.group(0).lower()
            tail = reason_match.group(1).strip().rstrip(".")
            if conj.startswith("because") or conj.startswith("due to") or any(
                w in tail.lower()
                for w in ("security", "performance", "compatibility", "compliance", "upgrade", "scale", "latency", "eol", "support")
            ):
                reason = tail
                parse_body = parse_body[: reason_match.start()].strip(" ,.;")

        # 4. Detect transition & previous value
        is_transition = any(re.search(pat, lower) for pat in TRANSITION_PATTERNS)
        previous_value: Optional[str] = None
        event_name: Optional[str] = None

        # Strip temporal prefix like "Currently, ", "Previously, ", "In 2024, "
        parse_body = re.sub(
            r"^(?:currently|presently|as of today|previously|formerly|originally|initially)\s*,?\s*",
            "",
            parse_body,
            flags=re.IGNORECASE,
        ).strip()

        # 5. Extract dependencies if stated ("X depends on Y", "X relies on Y", "X requires Y")
        dependencies: list[DependencySpec] = []
        dep_match = re.match(
            r"^(?P<subj>.+?)\s+(?:depends on|relies on|requires|is powered by|connects to|runs on)\s+(?P<target>.+?)[.!?]?$",
            parse_body,
            flags=re.IGNORECASE,
        )
        if dep_match:
            subj = dep_match.group("subj").strip()
            target = dep_match.group("target").strip()
            # "Server A runs on Linux" vs "Reporting Service depends on PostgreSQL"
            if re.search(r"\b(?:depends on|relies on|requires|connects to)\b", parse_body, re.IGNORECASE):
                dependencies.append(
                    DependencySpec(
                        target_entity=target,
                        relationship="depends_on",
                        detail=cleaned,
                    )
                )
                return (
                    Claim(
                        subject=subj,
                        attribute="dependency",
                        value=target,
                        raw_value=target,
                        polarity="positive" if polarity == "positive" else "negative",
                        cardinality=Cardinality.MULTI_VALUED,
                        is_transition=is_transition,
                        reason=reason,
                        uncertainty_markers=uncertainty_hits,
                        dependencies=dependencies,
                        extraction_confidence=0.92 if not uncertainty_hits else 0.50,
                        extraction_method="deterministic_nlp",
                    ),
                    ctx_scope,
                )

        # 6. Explicit migration/transition patterns
        mig_match = re.match(
            r"^(?P<subj>.+?)\s+(?:has\s+)?(?:migrated|upgraded|downgraded|switched|moved|changed|transitioned|updated)\s+"
            r"(?:(?P<attr_hint>database|db|python|runtime|cloud|framework|owner|host|server|version)\s+)?"
            r"(?:from\s+(?P<prev>.+?)\s+)?to\s+(?P<val>.+?)[.!?]?$",
            parse_body,
            flags=re.IGNORECASE,
        )
        if mig_match:
            subj = mig_match.group("subj").strip()
            val = mig_match.group("val").strip()
            prev = mig_match.group("prev").strip() if mig_match.group("prev") else None
            hint = mig_match.group("attr_hint") or ""
            attr = self._infer_attribute_from_value(f"{hint} {val}", parse_body)
            event_name = f"{subj} {attr} transition to {val}"
            return (
                Claim(
                    subject=subj,
                    attribute=attr,
                    value=val,
                    raw_value=val,
                    polarity="positive",
                    cardinality=self._cardinality_for(attr),
                    is_transition=True,
                    previous_value=prev,
                    reason=reason,
                    event_name=event_name,
                    uncertainty_markers=uncertainty_hits,
                    extraction_confidence=0.93 if not uncertainty_hits else 0.50,
                    extraction_method="deterministic_nlp",
                ),
                ctx_scope,
            )

        # Replace pattern: "Server A replaced PostgreSQL with MongoDB"
        rep_match = re.match(
            r"^(?P<subj>.+?)\s+replaced\s+(?P<prev>.+?)\s+with\s+(?P<val>.+?)[.!?]?$",
            parse_body,
            flags=re.IGNORECASE,
        )
        if rep_match:
            subj = rep_match.group("subj").strip()
            prev = rep_match.group("prev").strip()
            val = rep_match.group("val").strip()
            attr = self._infer_attribute_from_value(val, parse_body)
            return (
                Claim(
                    subject=subj,
                    attribute=attr,
                    value=val,
                    raw_value=val,
                    cardinality=self._cardinality_for(attr),
                    is_transition=True,
                    previous_value=prev,
                    reason=reason,
                    event_name=f"{subj} replaced {prev} with {val}",
                    uncertainty_markers=uncertainty_hits,
                    extraction_confidence=0.92 if not uncertainty_hits else 0.50,
                    extraction_method="deterministic_nlp",
                ),
                ctx_scope,
            )

        # 7. Attribute-explicit pattern: "<Subject>'s <attr> is <val>" or "<attr> of <Subject> is <val>"
        poss_match = re.match(
            r"^(?P<subj>.+?)'s\s+(?P<attr>[a-zA-Z0-9_ ]+?)\s+(?:is|was|are|equals?)\s+(?P<val>.+?)[.!?]?$",
            parse_body,
            flags=re.IGNORECASE,
        )
        if poss_match:
            subj = poss_match.group("subj").strip()
            attr = self._canonicalize_attribute(poss_match.group("attr"), parse_body)
            val = poss_match.group("val").strip()
            return (
                Claim(
                    subject=subj,
                    attribute=attr,
                    value=val,
                    raw_value=val,
                    polarity=polarity,
                    cardinality=self._cardinality_for(attr),
                    is_transition=is_transition,
                    reason=reason,
                    uncertainty_markers=uncertainty_hits,
                    extraction_confidence=0.90 if not uncertainty_hits else 0.48,
                    extraction_method="deterministic_nlp",
                ),
                ctx_scope,
            )

        # 8. Standard SVO / Copula patterns: "<Subject> uses/runs/is/has/supports/lives in/located in <Value>"
        svo_match = re.match(
            r"^(?P<subj>.+?)\s+"
            r"(?P<verb>(?:currently|now|still|primarily|typically)?\s*"
            r"(?:uses?|used|runs?|ran|runs on|is hosted in|is located in|is deployed in|"
            r"is owned by|is managed by|is led by|is based in|is written in|"
            r"supports?|has|have|had|maintains?|requires?|sets?|lives in|works at|works in|"
            r"is|was|are|were|equals?))\s+"
            r"(?P<val>.+?)[.!?]?$",
            parse_body,
            flags=re.IGNORECASE,
        )
        if svo_match:
            subj = svo_match.group("subj").strip()
            verb = svo_match.group("verb").strip().lower()
            val = svo_match.group("val").strip()
            # Clean leading "a/an/the" only if not part of proper noun
            val_clean = re.sub(r"^(?:currently|now)\s+", "", val, flags=re.IGNORECASE).strip()

            # Detect "now uses" inside verb
            if "now" in verb:
                is_transition = True

            attr = self._infer_attribute_from_verb_and_value(verb, val_clean, parse_body)
            conf = 0.88 if not uncertainty_hits else 0.48
            return (
                Claim(
                    subject=subj,
                    attribute=attr,
                    value=val_clean,
                    raw_value=val_clean,
                    polarity=polarity,
                    cardinality=self._cardinality_for(attr),
                    is_transition=is_transition,
                    reason=reason,
                    uncertainty_markers=uncertainty_hits,
                    extraction_confidence=conf,
                    extraction_method="deterministic_nlp",
                ),
                ctx_scope,
            )

        # 9. Fallback for short/ambiguous/unstructured statements
        words = parse_body.split()
        if len(words) >= 3:
            subj = " ".join(words[:2])
            val = " ".join(words[2:]).rstrip(".!?")
            conf = 0.45 if uncertainty_hits or len(words) < 4 else 0.62
        else:
            subj = parse_body or "unknown"
            val = parse_body or ""
            conf = 0.25

        return (
            Claim(
                subject=subj,
                attribute="statement",
                value=val,
                raw_value=val,
                polarity=polarity,
                cardinality=Cardinality.SINGLE_VALUED,
                is_transition=is_transition,
                reason=reason,
                uncertainty_markers=uncertainty_hits,
                extraction_confidence=conf,
                extraction_method="deterministic_nlp",
            ),
            ctx_scope,
        )

    def _extract_context_from_text(self, text: str) -> tuple[dict[str, str], str]:
        """Extract explicit context qualifiers (environment, project, location, department, etc.)."""
        ctx: dict[str, str] = {}
        remaining = text

        # Environment qualifiers: "in production", "in testing", "in staging", "in dev"
        env_pattern = re.compile(
            r"\b(?:in|for|on)\s+(?:the\s+)?(production|prod|staging|stage|testing|test|qa|development|dev|sandbox)\b(?:\s+environment)?",
            re.IGNORECASE,
        )
        m_env = env_pattern.search(remaining)
        if m_env:
            raw_env = m_env.group(1).lower()
            ctx["environment"] = CONTEXT_ENV_MAP.get(raw_env, raw_env)
            remaining = (remaining[: m_env.start()] + " " + remaining[m_env.end() :]).strip()

        # Project qualifiers: "for Project Alpha", "in Project Beta", "under Project Apollo"
        proj_pattern = re.compile(
            r"\b(?:for|in|on|under)\s+(Project\s+[A-Z0-9][A-Za-z0-9_-]*)",
            re.IGNORECASE,
        )
        m_proj = proj_pattern.search(remaining)
        if m_proj:
            ctx["project"] = m_proj.group(1).strip().lower()
            remaining = (remaining[: m_proj.start()] + " " + remaining[m_proj.end() :]).strip()

        # Department qualifiers: "in Engineering department", "for Finance team"
        dept_pattern = re.compile(
            r"\b(?:for|in)\s+(?:the\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:department|team|division)\b"
        )
        m_dept = dept_pattern.search(remaining)
        if m_dept:
            ctx["department"] = m_dept.group(1).strip().lower()
            remaining = (remaining[: m_dept.start()] + " " + remaining[m_dept.end() :]).strip()

        # Cloud region / datacenter qualifiers: "in us-east-1", "in eu-west-1"
        # Skip extracting as a context modifier if the main predicate itself is location-setting
        if not re.search(
            r"\b(?:is hosted in|is located in|is deployed in|is based in|lives in|moved to)\b",
            remaining,
            re.IGNORECASE,
        ):
            region_pattern = re.compile(
                r"\b(?:in|at)\s+((?:us|eu|ap|sa|ca|me|af)-(?:east|west|north|south|central|northeast|southeast|southwest|northwest)-\d)\b",
                re.IGNORECASE,
            )
            m_reg = region_pattern.search(remaining)
            if m_reg:
                ctx["location"] = m_reg.group(1).lower()
                remaining = (remaining[: m_reg.start()] + " " + remaining[m_reg.end() :]).strip()

        # Time period qualifiers: "in Q1 2025", "in 2024", "during 2023"
        period_pattern = re.compile(
            r"\b(?:in|during|for)\s+(Q[1-4]\s+\d{4}|\d{4})\b",
            re.IGNORECASE,
        )
        m_per = period_pattern.search(remaining)
        if m_per:
            ctx["time_period"] = m_per.group(1).strip().lower()
            remaining = (remaining[: m_per.start()] + " " + remaining[m_per.end() :]).strip()

        remaining = re.sub(r"\s+", " ", remaining).strip(" ,")
        return ctx, remaining

    def _canonicalize_attribute(self, raw_attr: str, full_text: str) -> str:
        low = raw_attr.strip().lower().replace(" ", "_")
        mapping = {
            "python": "python_version",
            "python_version": "python_version",
            "py_version": "python_version",
            "node_version": "nodejs_version",
            "nodejs_version": "nodejs_version",
            "db": "database",
            "database": "database",
            "datastore": "database",
            "primary_database": "database",
            "owner": "owner",
            "maintainer": "owner",
            "lead": "owner",
            "tech_lead": "owner",
            "status": "status",
            "state": "status",
            "location": "location",
            "region": "location",
            "cloud": "cloud_provider",
            "cloud_provider": "cloud_provider",
            "budget": "budget",
            "port": "port",
            "role": "role",
            "title": "role",
            "framework": "framework",
            "os": "operating_system",
            "operating_system": "operating_system",
            "sla": "sla",
            "version": "version",
        }
        if low in mapping:
            return mapping[low]
        return low or self._infer_attribute_from_value(full_text, full_text)

    def _infer_attribute_from_value(self, value_hint: str, full_text: str) -> str:
        combined = f"{value_hint} {full_text}".lower()
        if re.search(r"\bpython\b", combined):
            return "python_version"
        if re.search(r"\bnode(?:\.?js)?\b", combined):
            return "nodejs_version"
        if re.search(r"\bjava\b", combined):
            return "java_version"
        if re.search(r"\bgo(?:lang)?\s*\d", combined):
            return "go_version"
        if re.search(
            r"\b(?:postgres(?:ql)?|mysql|mongodb|mongo|sqlite|redis|valkey|memcached|dragonfly|"
            r"elasticsearch|opensearch|cassandra|dynamodb|cockroachdb|oracle|mariadb|snowflake|bigquery)\b",
            combined,
        ):
            return "database"
        if re.search(
            r"\b(?:us|eu|ap|sa|ca|me|af)-(?:east|west|north|south|central|northeast|southeast|southwest|northwest)-\d\b",
            combined,
        ):
            return "location"
        if re.search(r"\b(?:aws|amazon web services|gcp|google cloud|azure|cloudflare|heroku)\b", combined):
            return "cloud_provider"
        if re.search(r"\b(?:ubuntu|debian|alpine|linux|windows|macos|rhel|centos)\b", combined):
            return "operating_system"
        if re.search(r"\b(?:django|fastapi|flask|react|next\.js|vue|spring|streamlit|pytorch|tensorflow)\b", combined):
            return "framework"
        if re.search(r"\bport\s+\d+\b|\b\d{4,5}\b", combined) and "port" in combined:
            return "port"
        if re.search(r"\$\s*\d|\bbudget\b", combined):
            return "budget"
        if re.search(r"\b(?:owner|lead|manager|maintained by|owned by)\b", combined):
            return "owner"
        return "attribute_value"

    def _infer_attribute_from_verb_and_value(
        self, verb: str, value: str, full_text: str
    ) -> str:
        v = verb.lower()
        if any(k in v for k in ("located in", "hosted in", "deployed in", "based in", "lives in")):
            return "location"
        if any(k in v for k in ("owned by", "managed by", "led by")):
            return "owner"
        if "written in" in v:
            return "language"
        if "supports" in v:
            return "supports_feature"
        if "works at" in v or "works in" in v:
            return "organization"
        if "port" in value.lower():
            return "port"
        inferred = self._infer_attribute_from_value(value, full_text)
        if inferred != "attribute_value":
            return inferred
        if v in ("is", "was", "are", "were", "has", "have", "had"):
            low_val = value.lower()
            if any(w in low_val for w in ("active", "deprecated", "archived", "offline", "online", "healthy", "paused")):
                return "status"
            if any(w in low_val for w in ("engineer", "director", "lead", "architect", "manager", "admin", "analyst")):
                return "role"
        return "attribute_value"

    @staticmethod
    def _cardinality_for(attribute: str) -> Cardinality:
        if attribute in MULTI_VALUED_ATTRIBUTES:
            return Cardinality.MULTI_VALUED
        return Cardinality.SINGLE_VALUED
