"""
PROJECT NOVA - Intelligent Query Router (IQR) Engine
===================================================
Hybrid Multi-Stage Query Routing (HMSQR):
- Tier 0: 0ms Deterministic Heuristics
- Tier 1: SLM-driven Semantic Analysis & Volatility Scoring
- Tier 2: Hard Policy Overrides & Sub-Query Decomposition
- Dataset Logger: Automatically appends routing traces to data/routing_dataset.jsonl
"""

import json
import logging
import re
from pathlib import Path
from typing import Optional, Set

from config import settings
from core.base_model import BaseLLMAdapter
from intelligence.schemas import KnowledgeVolatility, QueryIntent, RouteType, RoutingDecision, SubQueryPlan
from intelligence.signals import COLLEGE_PATTERN, analyze_signals
from models import get_llm

logger = logging.getLogger("nova.router")


def normalize_query(query: str) -> str:
    """
    Cleans typos, concatenated words, and punctuation to optimize search & routing.
    Examples:
      'wonlast' -> 'won last'
      'whois' -> 'who is'
      'whichis' -> 'which is'
      'whatis' -> 'what is'
      'tellme' -> 'tell me'
      'asiacup' -> 'asia cup'
      'inodi' -> 'in odi'
      'fastest200' -> 'fastest 200'
    """
    if not query:
        return ""

    text = query.strip()

    # 1. Split letter-number or number-letter boundaries (e.g. '200in' -> '200 in', 'odi2023' -> 'odi 2023')
    text = re.sub(r"([a-zA-Z]+)(\d+)", r"\1 \2", text)
    text = re.sub(r"(\d+)([a-zA-Z]+)", r"\1 \2", text)

    # 2. Specific domain & common concatenated words
    fused_pairs = [
        (r"\bwonlast\b", "won last"),
        (r"\blastwon\b", "last won"),
        (r"\bwhois\b", "who is"),
        (r"\bwhatis\b", "what is"),
        (r"\bwhichis\b", "which is"),
        (r"\btellme\b", "tell me"),
        (r"\bhowmany\b", "how many"),
        (r"\bhowmuch\b", "how much"),
        (r"\bscoreof\b", "score of"),
        (r"\bwinnerof\b", "winner of"),
        (r"\brecordof\b", "record of"),
        (r"\binodi\b", "in odi"),
        (r"\bintest\b", "in test"),
        (r"\bint20\b", "in t20"),
        (r"\basiacup\b", "asia cup"),
        (r"\bworldcup\b", "world cup"),
        (r"\blastmatch\b", "last match"),
        (r"\bnewmentor\b", "new mentor"),
        (r"\bcurrentscore\b", "current score"),
        (r"\bwheather\b", "weather"),
        (r"\bweathr\b", "weather"),
        (r"\bqauntum\b", "quantum"),
        (r"\btodays\b", "today's"),
        (r"\btommorow\b", "tomorrow"),
    ]
    for pattern, replacement in fused_pairs:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # 2.5 Campus phonetic & typo cleanup (keeps PIET / Panipat Institute routing reliable from voice STT)
    text = re.sub(r"\bpani\s*(?:pat|path|put|pet|pt)\b", "Panipat", text, flags=re.IGNORECASE)
    text = re.sub(r"\beng(?:err?ing|inerr?ing|inering|ineerng|ineernig)\b", "Engineering", text, flags=re.IGNORECASE)
    text = re.sub(r"\bp\.?\s*i\.?\s*e\.?\s*t\.?\b", "PIET", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:pi\s+at|pie\s+it|pi\s+it|piate|piete|pyat|biet|biat|pait|peit|piety)\b", "PIET", text, flags=re.IGNORECASE)
    if re.search(
        r"\b(?:chairman|hod|director|principal|faculty|department|college|campus|institute|fees?|hostel|bus|admission|placement|tayal|panipat|samalkha|btech|cse|aiml)\b",
        text,
        re.IGNORECASE,
    ) or re.search(r"\b(?:tell\s+me\s+about|about|who\s+is|in|of|at|from)\s+(?:bite|pate|peat|pete|byte|bight|payet|paet)\b", text, re.IGNORECASE):
        text = re.sub(r"\b(?:bite|pate|peat|pete|byte|bight|payet|paet)\b", "PIET", text, flags=re.IGNORECASE)

    # 3. Clean up multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


ROUTER_SYSTEM_PROMPT = """You are NOVA's Intelligent Query Routing Engine.
Your job is to analyze the user's natural language query and determine the optimal knowledge route.

AVAILABLE ROUTES:
1. INTERNAL_LLM:
   - Stable concepts, definitions, explanations, mathematics, reasoning, creative writing, casual chat, programming algorithms.
   - Low or very low knowledge volatility (e.g. "What is photosynthesis?", "Explain quicksort", "What does 'current' mean in electrical circuits?").
   - Does NOT require external search.

2. COLLEGE:
   - Questions about PIET (Panipat Institute of Engineering and Technology): admissions, fees, scholarships, departments, syllabus, faculty, HODs, academic calendar, timetables, hostels, campus buses, placements, campus facilities, or college notices.
   - Answered ONLY from the approved college database.

3. WEB_SEARCH:
   - Time-sensitive facts, recent events, sports results, tournament winners, breaking news, leadership changes, current software versions, prices, weather.
   - High or extreme volatility.
   - When web search is needed, generate 2 to 3 DIVERSE, targeted search queries covering different angles:
     Angle 1 (Canonical Outcome / Champions / Winners List): Official lists, historical records, or championship lists.
       * For tournaments/cups/records, ALWAYS include keywords like 'champions list', 'winners list', 'final scorecard', or 'record holder'.
       * Example: 'which team won last asia cup in cricket' -> 'Asia Cup cricket champions list winners'
     Angle 2 (Match Final / Result): The specific event final or climax.
       * Example: 'Asia Cup cricket final match winner result'
     Angle 3 (Disambiguated Context): Entity context with explicit sport / tournament name.
       * Example: 'Men Asia Cup cricket tournament history'
   - CRITICAL: Never generate a single query using only 'latest' (e.g. 'latest Asia Cup winner'), because search engines match fringe ongoing youth/blind tournaments or future schedules. Use 'champions list', 'winners list', 'final result' instead!

3. INTERNAL_RAG:
   - User's private or uploaded documents, internal company policies, resumes, personal notes.

4. HYBRID:
   - Multi-part queries requiring both conceptual understanding and external web/doc verification.
   - Decompose into distinct sub-queries.

KNOWLEDGE VOLATILITY GUIDELINES:
- Math / Physics / Grammar: VERY_LOW
- Algorithms / Core CS concepts: LOW
- Product specs / Company leadership / Laws: MEDIUM
- Software versions / Policy changes / News: HIGH
- Stock / Crypto prices / Live weather / Sports scores: EXTREME

CRITICAL PRINCIPLES:
- A query containing the word 'current' is NOT necessarily a web search if it refers to electrical current or general meaning!
- Distinguish between a conceptual question and a live fact question.
- SEARCH QUERIES MUST BE TARGETED KEYWORDS: Include the primary entities and the target outcome (e.g. 'winner', 'champions list', 'result', 'record holder').
"""


class IntelligentQueryRouter:
    """
    Orchestrates the multi-tier query routing pipeline.
    """

    def __init__(self, llm_adapter: Optional[BaseLLMAdapter] = None):
        # By default, use the configured Router SLM (Qwen 2.5 1.5B via llama.cpp or Ollama)
        self.llm = llm_adapter or get_llm(role="router")
        self.dataset_path = settings.DATA_DIR / "routing_dataset.jsonl"
        self._faculty_terms: Optional[Set[str]] = None
        self._ensure_dataset_dir()

    def _has_college_anchor(self, query: str) -> bool:
        """Tier-2 COLLEGE anchor guard: requires explicit PIET/college term or DB faculty alias/name."""
        if COLLEGE_PATTERN.search(query):
            return True
        if re.search(
            r"\b(piet|piety|peit|piate|piete|biat|biet|pait|panipat\s+(?:institute|engineering|college)|samalkha|kurukshetra\s+university|college|campus|"
            r"hod|department|departm[a-z]*|faculty|facult[a-z]*|syllabus|timetable|datesheet|"
            r"hostel|hostle|fees?|tuition|scholarship|admission|placement|semester|naac|nba|"
            r"aicte|b\.?tech|m\.?tech|b\.?pharm|mba|mca|bba|bca|library|canteen|intake|seats)\b",
            query,
            re.IGNORECASE,
        ):
            return True
        if self._faculty_terms is None:
            terms: Set[str] = set()
            if settings.COLLEGE_DB_PATH.exists():
                try:
                    import sqlite3
                    conn = sqlite3.connect(str(settings.COLLEGE_DB_PATH), timeout=3.0)
                    for a, n in conn.execute("SELECT alias, name FROM faculty_aliases").fetchall():
                        al = (a or "").strip().lower()
                        if len(al.split()) >= 2:
                            terms.add(al)
                        clean_full = re.sub(r"\b(?:prof|dr|mr|ms|mrs)\.?\b|[()]", " ", (n or "").lower())
                        clean_full = re.sub(r"\s+", " ", clean_full).strip()
                        if len(clean_full.split()) >= 2:
                            terms.add(clean_full)
                    conn.close()
                except Exception:
                    pass
            self._faculty_terms = terms
        ql = query.lower()
        if any(re.search(rf"\b{re.escape(t)}\b", ql) for t in (self._faculty_terms or ())):
            return True
        return False

    def _ensure_dataset_dir(self):
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)

    def route(self, query: str) -> RoutingDecision:
        """
        Executes the cascading routing pipeline:
        Tier 0 (Rules) -> Tier 1 (SLM Semantic) -> Tier 2 (Policy Gatekeeper)
        """
        cleaned_query = normalize_query(query)
        logger.info(f"Routing query: '{cleaned_query}' (original: '{query}')")

        # =========================================================================
        # TIER 0: Deterministic Signal & Rule Analysis (0ms Latency)
        # =========================================================================
        signal_result = analyze_signals(cleaned_query)
        if signal_result.is_conclusive and signal_result.decision:
            logger.info(f"Tier 0 Conclusive Route: {signal_result.decision.primary_route}")
            self._log_decision(signal_result.decision)
            return signal_result.decision

        # =========================================================================
        # TIER 1: Semantic SLM Classification (Knowledge Volatility & Decomposition)
        # =========================================================================
        user_prompt = f"Analyze and classify this query for routing:\nQuery: \"{cleaned_query}\""

        try:
            tier1_mode = getattr(settings, "TIER1_ROUTER_MODE", "forward_score")
            if tier1_mode == "forward_score" and hasattr(self.llm, "score_route_forward"):
                res = self.llm.score_route_forward(cleaned_query)
                decision = self._decision_from_compact(cleaned_query, res["r"], res["t"], tier="TIER_1_FORWARD")
            elif tier1_mode == "minimal_json" and hasattr(self.llm, "generate_minimal_route"):
                res = self.llm.generate_minimal_route(cleaned_query)
                decision = self._decision_from_compact(cleaned_query, res["r"], res["t"], tier="TIER_1_MINJSON")
            else:
                decision = self.llm.generate_structured(
                    prompt=user_prompt,
                    response_model=RoutingDecision,
                    system_prompt=ROUTER_SYSTEM_PROMPT,
                    temperature=settings.ROUTER_TEMPERATURE,
                )
                decision.tier_source = "TIER_1_SLM"
                decision.original_query = cleaned_query
        except Exception as e:
            logger.error(f"Tier 1 SLM classification failed: {e}. Falling back to default policy.")
            # Fallback if SLM fails
            decision = self._create_fallback_decision(cleaned_query, signal_result)

        # =========================================================================
        # TIER 2: Hard Policy Gatekeeper & Freshness Overrides
        # =========================================================================
        decision = self._apply_policy_overrides(decision, signal_result)

        # Ensure search_queries are populated and multi-angled if route requires WEB_SEARCH
        if decision.primary_route in [RouteType.WEB_SEARCH, RouteType.HYBRID]:
            if not decision.search_queries:
                decision.search_queries = [cleaned_query]

            # Augment queries if looking for winner/champions/records
            norm_lower = cleaned_query.lower()
            needs_outcome_expansion = any(w in norm_lower for w in ["won", "winner", "champion", "champions", "record", "score", "cup", "trophy", "final"])
            has_list_query = any(any(k in sq.lower() for k in ["champions list", "winners list", "record holder", "scorecard", "final result", "winners"]) for sq in decision.search_queries)

            if needs_outcome_expansion and not has_list_query:
                # Add a high-precision canonical list query
                canonical = re.sub(r"^(who\s+won|which\s+team\s+won|tell\s+me\s+who\s+has\s+the\s+record\s+of|what\s+is\s+the\s+score\s+of)\s*", "", cleaned_query, flags=re.IGNORECASE).strip()
                if "cup" in norm_lower or "trophy" in norm_lower or "tournament" in norm_lower:
                    decision.search_queries.append(f"{canonical} champions list winners")
                elif "record" in norm_lower:
                    decision.search_queries.append(f"{canonical} record holder")
                elif "score" in norm_lower:
                    decision.search_queries.append(f"{canonical} scorecard live match result")

            # Deduplicate while preserving order, cap at 3
            seen = set()
            unique_queries = []
            for q in decision.search_queries:
                q_clean = q.strip()
                if q_clean and q_clean.lower() not in seen:
                    seen.add(q_clean.lower())
                    unique_queries.append(q_clean)
            decision.search_queries = unique_queries[:3]

        # Log decision to training dataset for future custom model fine-tuning
        self._log_decision(decision)

        return decision

    def _apply_policy_overrides(self, decision: RoutingDecision, signals) -> RoutingDecision:
        """
        Enforces safety and correctness policies:
        - If query has explicit temporal trigger (e.g. 'latest in 2026') but was routed to INTERNAL,
          override to WEB_SEARCH.
        - High volatility facts (stock/weather/versions) MUST route to WEB_SEARCH.
        """
        # Policy A: Explicit Freshness Override
        if signals.has_temporal_trigger and decision.primary_route == RouteType.INTERNAL_LLM:
            decision.primary_route = RouteType.WEB_SEARCH
            decision.is_time_sensitive = True
            decision.requires_citations = True
            decision.tier_source = "TIER_2_POLICY_OVERRIDE"
            decision.reasoning += " [Policy Override: Query contains explicit temporal markers requiring fresh web evidence.]"
            if not decision.search_queries:
                decision.search_queries = [decision.original_query]

        # Policy B: Extreme Volatility Protection
        if decision.volatility == KnowledgeVolatility.EXTREME and decision.primary_route == RouteType.INTERNAL_LLM:
            decision.primary_route = RouteType.WEB_SEARCH
            decision.is_time_sensitive = True
            decision.requires_citations = True
            decision.tier_source = "TIER_2_POLICY_OVERRIDE"
            decision.reasoning += " [Policy Override: Extreme knowledge volatility mandates external verification.]"

        # Policy C: Private Document Protection
        if signals.has_document_trigger and decision.primary_route == RouteType.INTERNAL_LLM:
            decision.primary_route = RouteType.INTERNAL_RAG
            decision.tier_source = "TIER_2_POLICY_OVERRIDE"

        # Policy C-bis: Strict COLLEGE guard (requires college keyword or DB faculty alias/name)
        if decision.primary_route == RouteType.COLLEGE and not self._has_college_anchor(decision.original_query):
            q_orig = decision.original_query.strip()
            is_public_bio = bool(re.search(r"\b(who\s+(is|was)|biography|about)\b", q_orig, re.IGNORECASE))
            if is_public_bio or signals.has_temporal_trigger:
                decision.primary_route = RouteType.WEB_SEARCH
                decision.is_time_sensitive = bool(signals.has_temporal_trigger)
                decision.requires_citations = True
                decision.volatility = KnowledgeVolatility.HIGH if signals.has_temporal_trigger else KnowledgeVolatility.LOW
                decision.search_queries = decision.search_queries or [q_orig]
                decision.reasoning += " [Policy Override: No PIET/college anchor -> redirected from COLLEGE to INDIA_KB/WEB_SEARCH.]"
            else:
                decision.primary_route = RouteType.INTERNAL_LLM
                decision.is_time_sensitive = False
                decision.requires_citations = False
                decision.reasoning += " [Policy Override: No PIET/college anchor -> redirected from COLLEGE to INTERNAL_LLM.]"
            decision.tier_source = "TIER_2_POLICY_OVERRIDE"

        # Policy D: Strict time_sensitive & WEB_SEARCH guard — time_sensitive=True only when temporal signal exists;
        # conceptual/academic/chat/static-science queries stay on INTERNAL_LLM; genuine external entity & media/recommendation lookups stay on WEB_SEARCH.
        is_media_or_rec = bool(
            re.search(
                r"\b(?:suggest|recommend)(?:\s+me)?\b|\b(?:best|top|good)\s+(?:movies?|films?|shows?|series|anime|manhwa|manga|webtoons?|books?|games?)\b|"
                r"\b(?:movies?|films?|shows?|series|anime|manhwa|manga)\s+(?:based\s+on|like|about)\b",
                decision.original_query,
                re.IGNORECASE,
            )
        )
        is_conceptual_or_academic = (not is_media_or_rec) and bool(
            re.search(
                r"\b(math|maths|mathematics|algebra|calculus|geometry|physics|chemistry|biology|"
                r"python|java|c|c\+\+|pointers?|data\s+structures?|operating\s+systems?|networking|code|"
                r"algorithm|neural\s+network|machine\s+learning|quantum|relativity|thermodynamics|"
                r"black\s+holes?|photosynthesis|gravity|recursion|sorting|binary\s+search|http|sql|tcp|udp|"
                r"polymorphism|economics?|science|philosophy|programming|computer|space|solar\s+system|"
                r"planets?|continents?|chemical\s+formula|water|calculate|joke|riddle|poem|story)\b",
                decision.original_query,
                re.IGNORECASE,
            )
        )
        # Specific external factual lookups (movies, creators, directors, authors, founders, cast, box office, release dates)
        # MUST route via WEB_SEARCH (INDIA_KB -> qa_memory -> Wikipedia/DDG), never 1.5B parametric memory!
        is_external_who_or_media_fact = bool(
            re.search(
                r"\b(?:who\s+(?:directed|wrote|authored|founded|co-?founded|created|invented|discovered|built|"
                r"designed|composed|sang|performed|starred|plays|played|voices|voiced|produced|owns|owned|"
                r"runs|leads|heads|won|defeated|beat|hosted|scored|painted|sculpted)|"
                r"(?:director|writer|author|creator|founder|co-?founder|producer|composer|cast|star|stars|"
                r"singer|owner|ceo|coach|captain|mentor|release\s+date|box\s+office|budget|runtime|rating|"
                r"plot|story|ending|sequel|prequel|trailer|review|collection|gross)\s+of\b|"
                r"when\s+(?:was|is|did)\s+.+\s+(?:released?|launch(?:ed)?|born|died|founded|built|created|premiered?|announced?|coming\s+out))\b",
                decision.original_query,
                re.IGNORECASE,
            )
        )
        if decision.tier_source != "TIER_0_RULES" and not signals.has_temporal_trigger:
            decision.is_time_sensitive = False
            if decision.primary_route == RouteType.WEB_SEARCH:
                q_orig = decision.original_query.strip()
                is_empirical_entity_or_lookup = is_media_or_rec or is_external_who_or_media_fact or bool(
                    re.search(
                        r"\b(?:who\s+(?:is|was|are|won)|winner\s+of|champions?\s+of|capital\s+of|population\s+of|currency\s+of|"
                        r"(?:last|latest|recent|best|famous|top|first|upcoming|new)\s+(?:work|movie|film|show|song|album|book|series|video|novel|project)s?\s+(?:of|by)|"
                        r"(?:hindi|english)\s+meaning\s+of|meaning\s+of\s+.+\s+in\s+(?:hindi|english)|"
                        r"(?:video|videos|song|songs|filmography|discography|movies|awards)\s+of)\b",
                        q_orig,
                        re.IGNORECASE,
                    )
                    or re.match(r"^(?:tell\s+me\s+about|biography\s+of)\s+(?!me\b|yourself\b|you\b|us\b|your\b|this\b|that\b).{3,}$", q_orig, re.IGNORECASE)
                    or any(k in q_orig.lower() for k in ("chandrayaan", "lok sabha", "panipat", "aadhaar", "isro", "diwali", "holi", "taj mahal"))
                )
                if decision.intent == QueryIntent.CONVERSATIONAL or is_conceptual_or_academic or not is_empirical_entity_or_lookup:
                    decision.primary_route = RouteType.INTERNAL_LLM
                    decision.requires_citations = False
                    decision.volatility = KnowledgeVolatility.LOW
                    decision.tier_source = "TIER_2_POLICY_OVERRIDE"
                    decision.reasoning += " [Policy Override: No temporal/news signal -> routed to INTERNAL_LLM / INDIA_KB instead of WEB_SEARCH.]"

        # Policy E (Step 4): Public-figure / external entity / media facts & recommendations MUST NOT resolve from 1.5B parametric memory
        if decision.primary_route == RouteType.INTERNAL_LLM and not self._has_college_anchor(decision.original_query):
            q_orig = decision.original_query.strip()
            is_bio_or_entity_q = is_media_or_rec or is_external_who_or_media_fact or bool(
                re.search(
                    r"(?:^(?:who\s+(?:is|was)\s+(?!you\b|better\b)|tell\s+me\s+about\s+(?!me\b|yourself\b|you\b|us\b|your\b|this\b|that\b).{3,}$|biography\s+of\s+.+)|"
                    r"\b(?:last|latest|recent|best|famous|first)\s+(?:work|movie|film|show|song|album|book|series|video|novel)s?\s+(?:of|by)\b|"
                    r"\bhindi\s+meaning\s+of\b|\bmeaning\s+of\s+.+\s+in\s+hindi\b)",
                    q_orig,
                    re.IGNORECASE,
                )
            )
            if is_bio_or_entity_q and not is_conceptual_or_academic:
                decision.primary_route = RouteType.WEB_SEARCH
                decision.is_time_sensitive = False
                decision.requires_citations = True
                decision.volatility = KnowledgeVolatility.MEDIUM
                decision.tier_source = "TIER_2_POLICY_OVERRIDE"
                if not decision.search_queries:
                    decision.search_queries = [q_orig]
                decision.reasoning += " [Policy Override: Public-figure/external entity query routed via INDIA_KB/WEB_SEARCH instead of model memory.]"

        return decision

    @staticmethod
    def _decision_from_compact(query: str, route_str: str, is_ts: bool, tier: str) -> RoutingDecision:
        r_norm = str(route_str).upper().strip()
        try:
            rtype = RouteType(r_norm)
        except ValueError:
            rtype = RouteType.WEB_SEARCH
        return RoutingDecision(
            original_query=query,
            normalized_query=query,
            intent=QueryIntent.CONCEPTUAL if rtype == RouteType.INTERNAL_LLM else QueryIntent.FACTUAL,
            primary_route=rtype,
            volatility=(
                KnowledgeVolatility.HIGH if is_ts
                else (KnowledgeVolatility.LOW if rtype == RouteType.INTERNAL_LLM else KnowledgeVolatility.MEDIUM)
            ),
            is_time_sensitive=bool(is_ts),
            requires_citations=(rtype != RouteType.INTERNAL_LLM),
            confidence=0.9,
            reasoning=f"Compact Tier-1 route ({tier})",
            search_queries=[query] if rtype == RouteType.WEB_SEARCH else [],
            tier_source=tier,
        )

    def _create_fallback_decision(self, query: str, signals, reason: str = "SLM validation failure") -> RoutingDecision:
        """
        Failure-specific deterministic fallback policy:
        Treats document triggers, code/math queries, and temporal queries distinctly.
        """
        if signals.has_document_trigger:
            return RoutingDecision(
                original_query=query,
                primary_route=RouteType.INTERNAL_RAG,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.MEDIUM,
                is_time_sensitive=False,
                requires_citations=True,
                confidence=0.85,
                reasoning=f"Deterministic fallback ({reason}): User query references attached document/file.",
                tier_source="FALLBACK_DOCUMENT_POLICY",
                search_queries=[],
            )

        if signals.has_temporal_trigger:
            return RoutingDecision(
                original_query=query,
                primary_route=RouteType.WEB_SEARCH,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.HIGH,
                is_time_sensitive=True,
                requires_citations=True,
                confidence=0.80,
                reasoning=f"Deterministic fallback ({reason}): Query contains temporal freshness triggers.",
                tier_source="FALLBACK_TEMPORAL_POLICY",
                search_queries=[query],
            )

        # General safety default for factual uncertainty (preserve non-temporal status for local India KB check)
        return RoutingDecision(
            original_query=query,
            primary_route=RouteType.WEB_SEARCH,
            intent=QueryIntent.FACTUAL,
            volatility=KnowledgeVolatility.MEDIUM,
            is_time_sensitive=bool(signals.has_temporal_trigger),
            requires_citations=True,
            confidence=0.75,
            reasoning=f"Deterministic fallback ({reason}): Defaulting safely to external retrieval.",
            tier_source="FALLBACK_DEFAULT_POLICY",
            search_queries=[query],
        )

    def _log_decision(self, decision: RoutingDecision):
        """
        Persists every routing decision as a JSONL entry.
        Builds the 2,000-5,000 training dataset for your future proprietary model!
        """
        try:
            with open(self.dataset_path, "a", encoding="utf-8") as f:
                f.write(decision.model_dump_json() + "\n")
        except Exception as e:
            logger.warning(f"Failed to append to routing dataset: {e}")

