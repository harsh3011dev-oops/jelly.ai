"""
PROJECT NOVA - Tier 0 Heuristic Signal Detector
Fast, regex-based, 0ms latency pre-classification.
Filters out obvious code, math, greetings, and private document queries before model inference.
"""

import re
from typing import Optional
from pydantic import BaseModel
from intelligence.schemas import KnowledgeVolatility, QueryIntent, RouteType, RoutingDecision


class SignalAnalysis(BaseModel):
    is_conclusive: bool = False
    decision: Optional[RoutingDecision] = None
    has_temporal_trigger: bool = False
    has_document_trigger: bool = False


# Regex patterns for deterministic checks
GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|good\s+(morning|afternoon|evening|night)|howdy|greetings|"
    r"how\s+are\s+you(\s+(doing|today))?|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|"
    r"who\s+are\s+you|what\s+can\s+you\s+do|nice\s+to\s+meet\s+you|"
    r"thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much)?|bye|goodbye|ok(?:ay)?|cool|great|"
    r"tell\s+me\s+a\s+joke)[\s!?.Ready]*$",
    re.IGNORECASE,
)

CHAT_CONVERSATIONAL_PATTERN = re.compile(
    r"^(?:(?:hey|hi|hello|bhai|yaar|bro)[,\s]+)?(?:i'?m|i\s+am(?:\s+feeling)?|i\s+feel|feeling)\s+(?:very\s+|so\s+|getting\s+|too\s+)?"
    r"(?:bored|confused|tired|sleepy|sad|lonely|happy|excited|stressed|nervous|stuck|hungry|discouraged)\b|"
    r"^(?:let'?s\s+chat|talk\s+to\s+me|say\s+something\s+funny|make\s+me\s+laugh|cheer\s+me\s+up|"
    r"tell\s+me\s+(?:a\s+)?(?:short\s+|friendly\s+)?(?:joke|study\s+tip|tip)|i\s+failed\s+my\s+.*(?:test|exam)\b|what\s+can\s+you\s+help\s+.*\bwith\b)",
    re.IGNORECASE,
)

INVITATION_CHAT_PATTERN = re.compile(
    r"^(?:ask\s+me\s+(?:anything|something|a\s+question)|teach\s+me(?:\s+about)?|"
    r"i\s+want\s+to\s+learn(?:\s+about)?|help\s+me\s+learn|can\s+we\s+talk\s+about|"
    r"let'?s\s+(?:talk|chat|discuss)(?:\s+about)?|quiz\s+me(?:\s+on)?|test\s+me(?:\s+on)?)\b",
    re.IGNORECASE,
)

DEFINITION_PATTERN = re.compile(
    r"^(what\s+does\s+(the\s+word\s+)?['\"]?(\w+)['\"]?\s+mean|define\s+['\"]?(\w+)['\"]?|definition\s+of\s+['\"]?(\w+)['\"]?)",
    re.IGNORECASE
)

MATH_PATTERN = re.compile(
    r"^(calculate|compute|solve|integrate|differentiate|what\s+is\s+the\s+derivative\s+of|evaluate|"
    r"what\s+is\s+[\d+\-*/\^().\s=x]+$|"
    r".*\b(\d+[\.\d]*)\s*(multiplied\s+by|times|divided\s+by|plus|minus|\+|\*|/|-)\s*(\d+[\.\d]*)|"
    r".*\b\d+%\s+of\s+\d+|"
    r".*\bconvert\s+[\d\.]+\s*(kilometres?|kilometers?|km|metres?|meters?|m|miles?|kg|grams?|pounds?|lbs?)\s+(in|into|to)\s+\w+|"
    r".*\bbinary\s+(number\s+)?[01]+\s+in\s+decimal|"
    r".*\bhow\s+many\s+sides\s+does\s+a\s+(triangle|quadrilateral|pentagon|hexagon|heptagon|octagon|nonagon|decagon)\s+have)",
    re.IGNORECASE
)

CODE_SYNTAX_PATTERN = re.compile(
    r"(\b(code|script|function|program|snippet|algo)\s+(for|to|in|of)\b|"
    r"^(give\s+me|write|create|provide|show\s+me|generate)\s+.*(code|function|program|script|snippet|implementation)|"
    r"how\s+to\s+(implement|write|code)|"
    r"palindrome|invert\s+binary\s+tree|quicksort|merge\s+sort|bubble\s+sort|reverse\s+(a\s+)?string|"
    r"regex\s+for|fix\s+(this\s+)?(error|bug|keyerror|syntaxerror|typeerror))",
    re.IGNORECASE
)

DOCUMENT_PATTERN = re.compile(
    r"(my\s+(uploaded\s+)?(pdf|document|file|notes|doc|resume)|in\s+the\s+attachment|summarize\s+this\s+file|according\s+to\s+my\s+doc)",
    re.IGNORECASE
)

COLLEGE_PATTERN = re.compile(
    r"(\b(?:piet|piety|peit|piate|piete|biat|biet|pait)\b|\bp\.?\s*i\.?\s*e\.?\s*t\.?\b|"
    r"\bpani\s*(?:pat|path|put|pet|pt)\s+(?:institute|eng[a-z]*|college)\b|panipat\s+institute|samalkha|kurukshetra\s+university|\bnaac\b|\bnba\b|"
    r"\b(?:dp|sd|sm)\s+sir\b|"
    r"\b(?:prof\.?\s*)?(?:dr\.?\s*)?(?:"
    r"dev[ae]ndra\s+prasad|basant\s+(?:kumar\s+)?verma|shakti\s+(?:arora|kumar)|"
    r"s\.?\s*r\.?\s*pandey|suman\s+mann|vinay\s+khatri|deepak\s+(?:prabhakar\s+)?bhagwat|deepak\s+singla|"
    r"jyoti\s+bhardwaj|anju\s+bhand[aw]*ari(?:\s+gandhi)?|sudershan\s+dhamija|dhirendra\s+singhal|"
    r"stuti\s+mehla|daisy\s+arora|manju\s+sardana|gurpreet\s+singh(?:\s+bhamra)?|manoj\s+arora|"
    r"rohit\s+garg|suresh\s+(?:chand\s+)?gupta|dinesh\s+(?:chander\s+)?verma|vishal\s+dabra|"
    r"sunil\s+dhull|himanshu\s+jain|sanjeev\s+kumar|"
    r"rakesh\s+tayal|shubham\s+tayal|hari\s*om\s+tayal|hariom\s+tayal|suresh\s+tayal|rajeev\s+tayal|member\s+bog)\b|"
    r"\b(hod|head\s+of\s+department)\s+(of\s+)?(cse|aiml|aids|ece|it|mech|mechanical|civil|textile|cyber|ash|applied\s+sciences|mca|mba|bba|bca|b\.?pharm|pharmacy)\b|"
    r"\b(cse|aiml|aids|ece|mech|civil|cyber|ash)\s+hod\b|"
    r"(b\.?tech|mba|mca|bba|bca|b\.?pharm).{0,25}(fee|fees|feee|tuition|tution|intake|intke|seats|syllabus|syllbus|timetable|datesheet|hostel|hostle|bus|placement|placment|scholarship|schlarship|branches|departm[a-z]*)|"
    r"(college|campus|campas)\s+(fee|fees|hostel|hostle|bus|transport|trnsport|canteen|library|librry|placement|placment|calendar|calender|timetable|datesheet|notice|admission))",
    re.IGNORECASE,
)

# Strong temporal signals that indicate live internet search
TEMPORAL_PATTERNS = [
    r"\blatest\b",
    r"\btoday('s)?\b",
    r"\byesterday('s)?\b",
    r"\bright\s+now\b",
    r"\b(news|headlines?|current\s+affairs|breaking|live\s+updates?|recent(?:ly)?|trending|happened\s+today)\b",
    r"\belection(?:\s+results?)?\b",
    r"\b(stock|share|crypto|bitcoin|gold|silver|petrol|diesel|nifty(?:\s+50)?|sensex)\s+(?:price|rate)s?\b",
    r"\b(?:closing\s+)?(?:price|rate)\s+of\s+(?:stock|share|crypto|bitcoin|gold|silver|petrol|diesel|nifty(?:\s+50)?|sensex)\b",
    r"\brepo\s+rate\b",
    r"\bwho\s+is\s+(the\s+)?(new|current)\b",
    r"\b(current\s+)?(prime\s+minister|chief\s+minister|president|governor|ceo|captain|coach)\s+of\b",
    r"\bnew\s+(mentor|coach|ceo|president|captain|leader|manager|signing|player|version|model|update|release|policy)\b",
    r"\bcurrent\s+(price|rate|status|version|ceo|president|governor|score|news|leader|release|mentor|coach|position|standings?|rank(?:ing)?|table|points?|form)\b",
    r"\bthis\s+(season|week|month|year)\b",
    r"\b(points?\s+table|league\s+table|standings)\b",
    r"\b(premier\s+league|ipl|champions\s+league|la\s+liga|bundesliga|serie\s+a)\s+(table|standings|position|rank|points)\b",
    r"\bbreaking\s+news\b",
    r"\blive\s+(score|updates?)\b",
    r"\bwho\s+won\s+the\b",
    r"\bwho\s+won\s+yesterday\b",
    r"\b(weather|wheather|forecast)\b",
    r"\btemperature\s+(today|right\s+now|in)\b",
    r"\b(?:in|on|by)?\s*20(?:2[7-9]|3\d)\b",  # Future years 2027-2039
    r"\bin\s+202[56]\b",
]
TEMPORAL_REGEX = re.compile("|".join(TEMPORAL_PATTERNS), re.IGNORECASE)

NEWS_CURRENT_AFFAIRS_PATTERN = re.compile(
    r"\b(news|headlines?|current\s+affairs|breaking\s+news|latest\s+(?:updates?|events?|news|headlines?|decision)|"
    r"live\s+(?:score|updates?|news)|(?:stock|share|crypto|bitcoin|gold|silver|petrol|nifty(?:\s+50)?)\s+(?:price|rate)s?|"
    r"(?:closing\s+)?(?:price|rate)\s+of\s+(?:stock|share|crypto|bitcoin|gold|silver|petrol|diesel|nifty(?:\s+50)?|sensex)|"
    r"current\s+(?:position|standings?|rank(?:ing)?|table|points?)|points?\s+table|league\s+table|standings\b|"
    r"exchange\s+rate|repo\s+rate|election\s+results?|trending\s+now|happened\s+(?:today|yesterday)|who\s+won\s+yesterday)\b",
    re.IGNORECASE,
)

# Public figures / historical / encyclopedic person & creative-credit queries (INDIA_KB -> WEB_SEARCH, never model memory)
PUBLIC_FIGURE_PATTERN = re.compile(
    r"^(?:who\s+(?:is|was)\s+(?!(?:you|better|worse|there|here|calling|speaking|talking|asking|that|this|the\s+new|the\s+current)\b)"
    r"(?:dr\.?\s+|prof\.?\s+|mr\.?\s+|ms\.?\s+|sir\s+)?[a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*){0,4}\??$|"
    r"who\s+(?:directed|wrote|authored|founded|co-?founded|created|invented|discovered|composed|sang|starred\s+in|produced|owns|owned|plays|played|voices|voiced)\s+.+|"
    r"(?:director|writer|author|creator|founder|producer|composer|cast|release\s+date|box\s+office|budget)\s+of\s+.+|"
    r"(?:tell\s+me\s+about|biography\s+of)\s+[a-z][a-z.'-]*(?:\s+[a-z][a-z.'-]*){0,4}\s+"
    r"(?:career|life|achievements?|biography|legacy|records?|contributions?)\b)",
    re.IGNORECASE,
)

# General academic / CS / science conceptual explanations with NO temporal/PIET/person markers
STATIC_CONCEPTUAL_EXPLAIN_RE = re.compile(
    r"^(?:explain|describe|compare|summarize|tell\s+me\s+about|why\s+(?:is|are|do|does)|how\s+(?:is|are|do|does)|what\s+is\s+(?:the\s+)?(?:difference|meaning|role|purpose)?)\b.*"
    r"\b(neural\s+networks?|machine\s+learning|deep\s+learning|artificial\s+intelligence|gravity|photosynthesis|"
    r"osmosis|rust(?:ing)?|evaporation|mitosis|polynomial|calculus|algebra|matrix|matrices|recursion|algorithm|"
    r"sorting|stack|heap|queue|linked\s+list|hash\s+table|binary\s+tree|binary\s+search|pointers?|arrays?|"
    r"data\s+structures?|operating\s+systems?|databases?|http|https|tcp|udp|dns|sql|sqlite|python|java|c\+\+|"
    r"c\s+programming|quantum(?:\s+(?:fluctuations?|mechanics|computing))?|qauntum(?:\s+fluctuations?)?|relativity|"
    r"thermodynamics|black\s+holes?|entity\s+relationship(?:\s+model)?|er\s+model|osi\s+model|dbms|database|"
    r"normalization|relational\s+model|memory|compiler|interpreter|polymorphism|inheritance|powerhouse\s+of\s+the\s+cell|continents)\b",
    re.IGNORECASE,
)

WEATHER_FAST_PATTERN = re.compile(
    r"\b(weather|wheather|forecast|humidity|aqi|temperature\s+(today|now|outside|in))\b",
    re.IGNORECASE,
)

# Static high-confidence facts & conceptual definitions for Tier-0 Fast-Path (0ms search latency)
STATIC_SCIENCE_PATTERNS = [
    r"chemical\s+formula\s+(of|for)\s+[\w\s]+",
    r"formula\s+(of|for)\s+(water|carbon\s+dioxide|salt|methane|glucose|ozone|table\s+salt)",
    r"((largest|smallest|hottest|coldest|closest|nearest)\s+planet|planet\s+(is\s+)?(the\s+)?(largest|smallest|hottest|coldest|closest|nearest))\s+(in|to)\s+(our\s+|the\s+)?(solar\s+system|earth|sun)",
    r"(speed\s+of\s+light|value\s+of\s+pi|atomic\s+number\s+of\s+\w+|boiling\s+point\s+of\s+\w+|freezing\s+point\s+of\s+\w+)",
    r"how\s+many\s+(planets|continents|bones\s+in\s+human\s+body)\b",
    r"photosynthesis(\s+in\s+simple\s+words)?",
    r"newton's\s+(first|second|third)\s+law(\s+of\s+motion)?",
]
STATIC_SCIENCE_REGEX = re.compile("|".join(STATIC_SCIENCE_PATTERNS), re.IGNORECASE)

STATIC_TECH_PATTERNS = [
    r"full\s+form\s+of\s+(cpu|ram|rom|gpu|html|http|https|api|url|bios|os|ip|tcp|udp|lan|wan|sql|ssd|hdd)",
    r"(primary|main)\s+function\s+of\s+(cpu|ram|rom|gpu|operating\s+system)",
    r"what\s+does\s+(a\s+)?(cpu|gpu|ram|rom)\s+do",
    r"difference\s+between\s+(an?\s+)?(ram\s+and\s+rom|tcp\s+and\s+udp|compiler\s+and\s+(an?\s+)?interpreter|ipv4\s+and\s+ipv6)",
    r"what\s+is\s+(the\s+difference\s+between\s+)?(ram|rom|cpu|gpu|binary\s+search|quicksort|merge\s+sort|bubble\s+sort|recursion)\b",
    r"define\s+an?\s+algorithm|what\s+is\s+an?\s+algorithm",
]
STATIC_TECH_REGEX = re.compile("|".join(STATIC_TECH_PATTERNS), re.IGNORECASE)

STATIC_GEO_PATTERNS = [
    r"capital\s+of\s+(france|germany|italy|spain|india|japan|australia|canada|brazil|russia|china|united\s+kingdom|uk|usa|united\s+states)",
    r"(highest\s+mountain|longest\s+river|deepest\s+ocean)\s+(in\s+the\s+world|on\s+earth)",
]
STATIC_GEO_REGEX = re.compile("|".join(STATIC_GEO_PATTERNS), re.IGNORECASE)


def analyze_signals(query: str) -> SignalAnalysis:
    """
    Evaluates fast deterministic rules against the user query.
    Returns conclusive decision if possible, or flags signals for Tier 1 & 2.
    """
    clean_query = query.strip()

    # 0. Check for PIET College queries (Tier 0 deterministic route; never leaks to live web)
    if COLLEGE_PATTERN.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.COLLEGE,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.MEDIUM,
                is_time_sensitive=False,
                requires_citations=True,
                confidence=0.98,
                reasoning="Tier 0: Query targets PIET college facts/faculty/fees and routes to College BM25 DB.",
                tier_source="TIER_0_RULES",
            ),
        )

    # 1. Check for simple Conversational Greetings, Casual Mood, & Invitations ("ask me anything about maths")
    is_casual_mood = bool(
        CHAT_CONVERSATIONAL_PATTERN.search(clean_query)
        and not NEWS_CURRENT_AFFAIRS_PATTERN.search(clean_query)
        and not WEATHER_FAST_PATTERN.search(clean_query)
    )
    is_invitation = bool(INVITATION_CHAT_PATTERN.search(clean_query) and not TEMPORAL_REGEX.search(clean_query))
    if GREETING_PATTERN.match(clean_query) or is_casual_mood or is_invitation:
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.INTERNAL_LLM,
                intent=QueryIntent.CONVERSATIONAL,
                volatility=KnowledgeVolatility.VERY_LOW,
                is_time_sensitive=False,
                requires_citations=False,
                confidence=1.0,
                reasoning="Tier 0: Conversational greeting, casual chat, or learning invitation resolves internally via LLM.",
                tier_source="TIER_0_RULES",
            ),
        )

    # 2. Check for Word Definitions / Language concepts (e.g. "What does the word current mean")
    if DEFINITION_PATTERN.search(clean_query) and not TEMPORAL_REGEX.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.INTERNAL_LLM,
                intent=QueryIntent.CONCEPTUAL,
                volatility=KnowledgeVolatility.VERY_LOW,
                is_time_sensitive=False,
                requires_citations=False,
                confidence=1.0,
                reasoning="Tier 0: Linguistic definition / conceptual explanation of a word does not require live web search.",
                tier_source="TIER_0_RULES",
            )
        )

    # 3. Check for Math / Physics / Logic calculations
    if MATH_PATTERN.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.INTERNAL_LLM,
                intent=QueryIntent.PROCEDURAL,
                volatility=KnowledgeVolatility.VERY_LOW,
                is_time_sensitive=False,
                requires_citations=False,
                confidence=1.0,
                reasoning="Tier 0: Pure mathematical / algorithmic logic can be resolved internally.",
                tier_source="TIER_0_RULES",
            )
        )

    # 3. Check for Code Generation / Algorithm implementation
    if CODE_SYNTAX_PATTERN.search(clean_query) and not TEMPORAL_REGEX.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.INTERNAL_LLM,
                intent=QueryIntent.PROCEDURAL,
                volatility=KnowledgeVolatility.LOW,
                is_time_sensitive=False,
                requires_citations=False,
                confidence=0.98,
                reasoning="Tier 0: Standard code/algorithm implementation uses internal parametric knowledge.",
                tier_source="TIER_0_RULES",
            )
        )

    # 4. Check for Static Science / Tech / Geography Fast-Path (0ms latency, zero search overhead)
    # Strict Guardrail: Temporal/freshness triggers MUST NOT be present
    has_temporal_guard = bool(TEMPORAL_REGEX.search(clean_query)) or bool(
        re.search(r"\b(202[4-9]|latest|today|yesterday|live|score|current|new|who\s+won)\b", clean_query, re.IGNORECASE)
    )
    if not has_temporal_guard:
        if STATIC_SCIENCE_REGEX.search(clean_query):
            return SignalAnalysis(
                is_conclusive=True,
                decision=RoutingDecision(
                    original_query=query,
                    primary_route=RouteType.INTERNAL_LLM,
                    intent=QueryIntent.CONCEPTUAL,
                    volatility=KnowledgeVolatility.VERY_LOW,
                    is_time_sensitive=False,
                    requires_citations=False,
                    confidence=1.0,
                    reasoning="Tier 0 Fast-Path: High-confidence static scientific fact resolves internally.",
                    tier_source="TIER_0_FAST_PATH",
                ),
                has_temporal_trigger=False,
            )

        if STATIC_TECH_REGEX.search(clean_query):
            return SignalAnalysis(
                is_conclusive=True,
                decision=RoutingDecision(
                    original_query=query,
                    primary_route=RouteType.INTERNAL_LLM,
                    intent=QueryIntent.CONCEPTUAL,
                    volatility=KnowledgeVolatility.VERY_LOW,
                    is_time_sensitive=False,
                    requires_citations=False,
                    confidence=1.0,
                    reasoning="Tier 0 Fast-Path: Standard technical concept/abbreviation definition resolves internally.",
                    tier_source="TIER_0_FAST_PATH",
                ),
                has_temporal_trigger=False,
            )

        if STATIC_GEO_REGEX.search(clean_query):
            return SignalAnalysis(
                is_conclusive=True,
                decision=RoutingDecision(
                    original_query=query,
                    primary_route=RouteType.INTERNAL_LLM,
                    intent=QueryIntent.FACTUAL,
                    volatility=KnowledgeVolatility.VERY_LOW,
                    is_time_sensitive=False,
                    requires_citations=False,
                    confidence=1.0,
                    reasoning="Tier 0 Fast-Path: Stable geographical/historical fact resolves internally.",
                    tier_source="TIER_0_FAST_PATH",
                ),
                has_temporal_trigger=False,
            )

        if STATIC_CONCEPTUAL_EXPLAIN_RE.search(clean_query) and not PUBLIC_FIGURE_PATTERN.search(clean_query):
            return SignalAnalysis(
                is_conclusive=True,
                decision=RoutingDecision(
                    original_query=query,
                    primary_route=RouteType.INTERNAL_LLM,
                    intent=QueryIntent.CONCEPTUAL,
                    volatility=KnowledgeVolatility.VERY_LOW,
                    is_time_sensitive=False,
                    requires_citations=False,
                    confidence=0.96,
                    reasoning="Tier 0 Fast-Path: Conceptual science/CS/academic explanation resolves internally.",
                    tier_source="TIER_0_FAST_PATH",
                ),
                has_temporal_trigger=False,
            )

    # 4A-bis. Fast-path for Public-Figure / Biographical queries -> INDIA_KB -> WEB_SEARCH (never model memory)
    # 4A-bis. Fast-path for Public-Figure / Officeholder / Biographical queries -> INDIA_KB -> WEB_SEARCH (0ms router!)
    is_officeholder_q = bool(
        re.search(
            r"\b(?:who\s+is\s+(?:the\s+)?(?:new|current)\s+(?:prime\s+minister|chief\s+minister|president|governor|head\s+coach|coach|captain|ceo|chairman|director|mentor)\s+of\b|"
            r"who\s+is\s+(?:the\s+)?(?:prime\s+minister|chief\s+minister|president|governor|ceo|head\s+coach|captain)\s+of\b)",
            clean_query,
            re.IGNORECASE,
        )
    )
    if is_officeholder_q:
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.WEB_SEARCH,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.HIGH,
                is_time_sensitive=True,
                requires_citations=True,
                confidence=0.98,
                reasoning="Tier 0: Current officeholder/leadership query routes directly to live WEB_SEARCH (0ms routing).",
                search_queries=[clean_query],
                tier_source="TIER_0_RULES",
            ),
            has_temporal_trigger=True,
        )

    if PUBLIC_FIGURE_PATTERN.search(clean_query) and not TEMPORAL_REGEX.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.WEB_SEARCH,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.MEDIUM,
                is_time_sensitive=False,
                requires_citations=True,
                confidence=0.96,
                reasoning="Tier 0: Public-figure/biographical fact routes via INDIA_KB -> WEB_SEARCH (not model memory).",
                search_queries=[clean_query],
                tier_source="TIER_0_RULES",
            ),
            has_temporal_trigger=False,
        )

    # 4B. Fast-path for live weather and news/current affairs -> immediate NOVA News DB + Live Search
    if WEATHER_FAST_PATTERN.search(clean_query) or NEWS_CURRENT_AFFAIRS_PATTERN.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.WEB_SEARCH,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.EXTREME,
                is_time_sensitive=True,
                requires_citations=True,
                confidence=0.98,
                reasoning="Tier 0: News, current affairs, or live weather query routes directly to NOVA retrieval.",
                search_queries=[clean_query],
                tier_source="TIER_0_RULES",
            ),
            has_temporal_trigger=True,
        )

    # 5. Check for Explicit Private Document triggers
    has_doc = bool(DOCUMENT_PATTERN.search(clean_query))
    if has_doc and not TEMPORAL_REGEX.search(clean_query):
        return SignalAnalysis(
            is_conclusive=True,
            decision=RoutingDecision(
                original_query=query,
                primary_route=RouteType.INTERNAL_RAG,
                intent=QueryIntent.FACTUAL,
                volatility=KnowledgeVolatility.MEDIUM,
                is_time_sensitive=False,
                requires_citations=True,
                confidence=0.95,
                reasoning="Tier 0: Explicit reference to user's uploaded document/file routes to Internal RAG.",
                tier_source="TIER_0_RULES",
            ),
            has_document_trigger=True,
        )

    # 5. Check for Temporal / Freshness triggers
    has_temporal = bool(TEMPORAL_REGEX.search(clean_query))

    return SignalAnalysis(
        is_conclusive=False,
        has_temporal_trigger=has_temporal,
        has_document_trigger=has_doc,
    )
