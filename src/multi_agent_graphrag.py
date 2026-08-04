"""
Multi-Agent GraphRAG System for Irish Knowledge Base
=====================================================
Implements a multi-agent pipeline with specialized models for each task:

Agents:
  1. QueryAnalysisAgent   — Extracts structured intent (fast model)
  2. SPARQLGenerationAgent — Generates optimized SPARQL (reasoning model: qwen-qwq-32b)
  3. KGRetrievalAgent     — Executes SPARQL against VRTI-KG (no LLM)
  4. WikipediaRetrievalAgent — Hybrid vector+keyword search (no LLM)
  5. SynthesisAgent       — Generates final answer (best conversational model)
"""

import re
import json
import time
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from groq_llm import GroqLLM
from vrti_kg_retriever import VRTIKGRetriever
from hybrid_retriever import HybridRetriever, RetrievalResult
from wikidata_reverse_search import WikidataReverseSearch
from vrti_schema import (
    years_to_centuries,
    century_uri,
    expand_place_name,
    GENDER_URI,
)


# ─────────────────────────────────────────────────────────────
#  Shared data structures
# ─────────────────────────────────────────────────────────────

@dataclass
class QueryIntent:
    """Structured representation of analysed query intent."""
    query_type: str = "general"          # biographical | temporal | place | lived_in | reverse_birth | reverse_death | general
    entity_names: List[str] = field(default_factory=list)
    era_keywords: List[str] = field(default_factory=list)
    year_range: Optional[Tuple[int, int]] = None   # (start_year, end_year)
    occupation_keywords: List[str] = field(default_factory=list)
    location: Optional[str] = None
    place_query_type: str = ""           # "lived_in" | "born_in" | "died_in" | ""
    gender_filter: Optional[str] = None  # "male" | "female" | None
    confidence: float = 0.0
    needs_vrti: bool = False
    needs_wikidata: bool = False
    original_query: str = ""


@dataclass
class AgentResult:
    """Result capsule from a single agent run."""
    agent_name: str
    success: bool
    data: object
    execution_time: float
    error: Optional[str] = None


# Common lead-ins for "tell me about <place>" style questions. Used to recover
# the place name when the classifier flags a query as a place but fails to put
# the name in entity_names (which previously left VRTI place data unused).
_PLACE_PREFIX_RE = re.compile(
    r'^\s*(?:'
    r'tell me (?:something |a bit )?about|'
    r'what(?:\'s| is| was| are)?(?: the)?(?: history of)?|'
    r'where(?:\'s| is| was)?|'
    r'give me (?:details|info(?:rmation)?)(?: on| about)?|'
    r'info(?:rmation)?(?: on| about)?|'
    r'(?:the )?history of|describe|about'
    r')\s+',
    re.IGNORECASE,
)


def _extract_count_surname(query: str) -> str:
    """From 'how many <surname>s are there?' → the surname (or '' if not a count)."""
    q = (query or '').strip()
    m = re.match(r'(?i)^\s*how many\s+(.+)$', q)
    if not m:
        return ''
    rest = m.group(1).strip().rstrip('?.!').strip()
    # drop leading "people named / surnamed / with the surname" FIRST
    rest = re.sub(
        r'(?i)^(people|persons|individuals|men|women)\s+'
        r'(named|called|surnamed|with the surname)\s+', '', rest).strip()
    # then drop trailing phrases like "are there", "in the DIB", "do we have", etc.
    rest = re.sub(
        r'(?i)\s+(are there|are we|are|were there|were|do we have|do you have|exist|'
        r'in the dib|in dib|in vrti|in the vrti|in the database|in the knowledge graph|'
        r'recorded|listed)\b.*$', '', rest).strip()
    rest = rest.strip(' ,."\'')
    if not rest:
        return ''
    # singularise a simple plural ("O'Sullivans" -> "O'Sullivan")
    if re.search(r'[a-z]s$', rest, re.IGNORECASE) and not rest.lower().endswith('ss'):
        rest = rest[:-1]
    # a surname is short; reject sentences/place phrases
    if len(rest.split()) > 3 or len(rest) > 30:
        return ''
    return rest


def _derive_place_name(query: str) -> str:
    """Best-effort place name from a free-text query (fallback for the classifier)."""
    if not query:
        return ''
    q = query.strip().rstrip('?.!').strip()
    q = _PLACE_PREFIX_RE.sub('', q).strip()
    q = re.sub(r'\s+in\s+ireland$', '', q, flags=re.IGNORECASE).strip()
    q = q.strip(' ,."\'')
    # Guard: a real place name is short; reject leftovers that are clearly a
    # full sentence rather than a name.
    if not q or len(q) > 50 or len(q.split()) > 6:
        return ''
    return q


# ─────────────────────────────────────────────────────────────
#  Agent 1 – Query Analysis
# ─────────────────────────────────────────────────────────────

class QueryAnalysisAgent:
    """
    Classifies the user query and extracts structured intent.
    Uses regex patterns first, then falls back to an LLM for ambiguous cases.
    Designed to run with a *fast/cheap* model (llama-3.1-8b-instant).
    """

    # Occupation vocabulary for keyword extraction
    # Occupation category -> trigger words. Each category key also has a Wikidata
    # occupation QID in WikidataReverseSearch._OCC_QIDS (with a dynamic Wikidata
    # lookup as fallback for anything not hardcoded). Categories are kept granular
    # so e.g. "engineers" returns engineers, not all scientists.
    _OCCUPATIONS = {
        'poet':         ['poet', 'poets', 'poetry', 'verse', 'lyricist', 'bard'],
        'writer':       ['writer', 'writers', 'author', 'authors', 'essayist',
                         'biographer', 'scribe', 'chronicler', 'man of letters'],
        'novelist':     ['novelist', 'novelists'],
        'playwright':   ['playwright', 'playwrights', 'dramatist', 'dramatists'],
        'journalist':   ['journalist', 'journalists', 'reporter', 'correspondent',
                         'broadcaster', 'newspaper editor'],
        'historian':    ['historian', 'historians', 'antiquarian', 'antiquary'],
        'politician':   ['politician', 'politicians', 'statesman', 'statesmen', 'political figure',
                         'td ', 'senator', 'taoiseach', 'mp ', 'political leader'],
        'revolutionary':['revolutionary', 'revolutionaries', 'rebel', 'rebels', 'insurgent',
                         'freedom fighter', 'fenian', 'nationalist', 'nationalists'],
        'soldier':      ['soldier', 'soldiers', 'military', 'general', 'commander', 'colonel',
                         'captain', 'volunteer', 'army officer'],
        'sailor':       ['sailor', 'sailors', 'seaman', 'mariner', 'naval officer', 'admiral'],
        'scientist':    ['scientist', 'scientists', 'researcher'],
        'physicist':    ['physicist', 'physicists'],
        'chemist':      ['chemist', 'chemists'],
        'mathematician':['mathematician', 'mathematicians'],
        'astronomer':   ['astronomer', 'astronomers', 'astronomy'],
        'geologist':    ['geologist', 'geologists'],
        'botanist':     ['botanist', 'botanists', 'naturalist', 'naturalists'],
        'engineer':     ['engineer', 'engineers', 'engineering'],
        'inventor':     ['inventor', 'inventors'],
        'philosopher':  ['philosopher', 'philosophers', 'philosophy'],
        'economist':    ['economist', 'economists'],
        'sociologist':  ['sociologist', 'sociologists'],
        'academic':     ['academic', 'academics', 'professor', 'professors', 'scholar',
                         'scholars', 'lecturer'],
        'educator':     ['teacher', 'teachers', 'educator', 'educators', 'schoolteacher',
                         'schoolmaster', 'schoolmistress', 'headmaster', 'headmistress',
                         'tutor', 'teaching'],
        'artist':       ['artist', 'artists', 'painter', 'painters', 'illustrator', 'designer'],
        'sculptor':     ['sculptor', 'sculptors'],
        'architect':    ['architect', 'architects', 'architecture'],
        'photographer': ['photographer', 'photographers', 'photography'],
        'musician':     ['musician', 'musicians', 'composer', 'composers', 'singer', 'singers',
                         'songwriter', 'instrumentalist', 'harpist'],
        'actor':        ['actor', 'actors', 'actress', 'actresses', 'performer', 'tragedian'],
        'clergy':       ['priest', 'bishop', 'archbishop', 'clergyman', 'clergy', 'friar',
                         'monk', 'nun', 'abbot', 'abbess', 'cardinal', 'theologian',
                         'missionary', 'religious', 'preacher', 'dean', 'rector'],
        'saint':        ['saint', 'saints'],
        'lawyer':       ['lawyer', 'lawyers', 'barrister', 'solicitor', 'judge', 'attorney',
                         'jurist', 'lord chancellor', 'attorney general'],
        'doctor':       ['doctor', 'doctors', 'physician', 'physicians', 'surgeon', 'surgeons',
                         'medic', 'apothecary'],
        'nurse':        ['nurse', 'nurses', 'nursing', 'midwife'],
        'explorer':     ['explorer', 'explorers', 'adventurer', 'navigator', 'discoverer',
                         'cartographer'],
        'businessperson':['businessman', 'businesswoman', 'businessmen', 'businesswomen',
                          'businessperson', 'businesspeople', 'business people', 'entrepreneur',
                          'merchant', 'industrialist', 'financier', 'banker', 'manufacturer'],
        'diplomat':     ['diplomat', 'diplomats', 'ambassador', 'envoy'],
        'civil servant':['civil servant', 'civil servants', 'public servant', 'administrator'],
        'police':       ['policeman', 'policewoman', 'police officer', 'constable', 'detective',
                         'garda'],
        'aviator':      ['aviator', 'aviators', 'pilot', 'pilots', 'airman'],
        'astronaut':    ['astronaut', 'astronauts', 'cosmonaut'],
        'athlete':      ['athlete', 'athletes', 'sportsman', 'sportswoman', 'sportsperson',
                         'footballer', 'hurler', 'boxer', 'cricketer', 'olympian', 'jockey',
                         'golfer'],
        'monarch':      ['king', 'queen', 'monarch', 'high king', 'chieftain', 'prince',
                         'princess', 'ruler'],
        'aristocrat':   ['aristocrat', 'aristocrats', 'noble', 'nobleman', 'noblewoman',
                         'earl', 'duke', 'duchess', 'baron', 'viscount', 'countess', 'gentry'],
        'librarian':    ['librarian', 'librarians'],
        'translator':   ['translator', 'translators'],
        'linguist':     ['linguist', 'linguists'],
        'publisher':    ['publisher', 'publishers', 'printer', 'printers'],
        'archaeologist':['archaeologist', 'archaeologists'],
    }

    def __init__(self, llm: GroqLLM):
        self.llm = llm
        self.name = "QueryAnalysisAgent"

    # ── public API ────────────────────────────────────────────

    def analyze(self, query: str) -> AgentResult:
        t0 = time.time()
        try:
            intent = self._analyze(query)
            return AgentResult(self.name, True, intent, time.time() - t0)
        except Exception as exc:
            return AgentResult(self.name, False,
                               QueryIntent(original_query=query),
                               time.time() - t0, str(exc))

    # ── private helpers ───────────────────────────────────────

    # Event/concept keywords that should NEVER trigger VRTI (no specific person named)
    _EVENT_KEYWORDS = [
        'great famine', 'an gorta mór', 'gorta mor', 'potato famine',
        'easter rising', 'easter 1916', '1916 rising',
        'war of independence', 'irish civil war', 'troubles',
        'celtic tiger', 'irish revolution', 'plantation of',
        'act of union', 'home rule', 'land league', 'land war',
        'flight of the earls', 'penal laws', 'reformation in ireland',
        'viking invasion', 'norman invasion', 'cromwellian',
        'irish independence', 'partition of ireland',
    ]

    def _is_event_query(self, query: str) -> bool:
        """Return True if query is purely about a historical event/concept (no specific person).

        IMPORTANT: Only uses explicit event keyword matching — no prefix-based detection.
        Prefix patterns like "tell me about" or "describe" are intentionally excluded
        because they apply to person queries too ("Tell me about Michael Collins").
        The LLM classifier handles ambiguous cases.
        """
        q = query.lower()
        return any(kw in q for kw in self._EVENT_KEYWORDS)

    def _analyze(self, query: str) -> QueryIntent:
        intent = QueryIntent(original_query=query)

        # 0. Event/concept check — but still look for named people embedded in the query.
        # e.g. "What was Collins' role in the War of Independence?" is an event query
        # BUT it contains a specific person → VRTI should also be queried for that person.
        if self._is_event_query(query):
            intent.query_type = "general"
            intent.needs_wikidata = True
            # Run LLM to detect if a specific named person is embedded in the event query
            llm_data = self._llm_classify(query)
            intent.entity_names = llm_data.get('entity_names', [])
            if intent.entity_names:
                # Named person + event query → query both VRTI (for person) and Wikipedia (for event)
                intent.needs_vrti = True
                print(f"  [QueryAnalysisAgent] Event+person query detected — entities: {intent.entity_names}")
            else:
                intent.needs_vrti = False
            return intent

        # 1. Year-range patterns (most specific – handle first)
        year_range = self._extract_year_range(query)
        if year_range:
            intent.year_range = year_range
            intent.query_type = "temporal"
            intent.needs_vrti = True

        # 2. Occupation keywords
        intent.occupation_keywords = self._extract_occupations(query)

        # 3. Gender detection (applies to any query type)
        gender = self._detect_gender(query)
        if gender:
            intent.gender_filter = gender
            intent.needs_vrti = True

        # 4. Reverse query patterns (who was born/died/lived in X)
        reverse = self._detect_reverse_query(query)
        if reverse:
            intent.query_type = reverse['type']
            intent.location   = reverse['location']
            intent.place_query_type = reverse['type']  # "lived_in" | "born_in" | "died_in"
            if reverse['type'] == 'lived_in':
                intent.needs_vrti    = True
                intent.needs_wikidata = False
            else:
                # reverse_birth / reverse_death: try VRTI first, Wikidata fallback
                intent.needs_vrti    = True
                intent.needs_wikidata = True
            return intent

        # 5. LLM classification for remaining intent fields
        llm_data = self._llm_classify(query)
        intent.entity_names  = llm_data.get('entity_names', [])
        intent.era_keywords  = llm_data.get('era_keywords', [])
        intent.confidence    = float(llm_data.get('confidence', 0.0))
        intent.needs_vrti    = intent.needs_vrti or bool(llm_data.get('needs_vrti', False))

        if intent.query_type in ("general", ""):
            intent.query_type = llm_data.get('entity_type', 'general')

        # Era keywords → also needs VRTI
        if intent.era_keywords or intent.occupation_keywords:
            intent.needs_vrti = True

        return intent

    # Ordinal word → century number
    _CENTURY_WORDS = {
        'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
        'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10,
        'eleventh': 11, 'twelfth': 12, 'thirteenth': 13, 'fourteenth': 14,
        'fifteenth': 15, 'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18,
        'nineteenth': 19, 'twentieth': 20, 'twenty-first': 21, 'twenty first': 21,
    }

    def _extract_year_range(self, query: str) -> Optional[Tuple[int, int]]:
        """Extract explicit year ranges or century references from free text."""
        # ── 1. Numeric year-range patterns (most precise) ───────────
        patterns = [
            (r'between\s+(\d{4})\s+and\s+(\d{4})', 2),
            (r'from\s+(\d{4})\s+to\s+(\d{4})',     2),
            (r'(\d{4})\s*[-–]\s*(\d{4})',            2),
            (r'(\d{4})s?\s+(?:to|through|until)\s+(\d{4})s?', 2),
            (r'in\s+the\s+(\d{4})0s',                1),   # "in the 1800s"
            (r'the\s+(\d{4})s\b',                    1),   # "the 1800s"
        ]
        for pattern, n_groups in patterns:
            m = re.search(pattern, query, re.IGNORECASE)
            if m:
                if n_groups == 1:
                    decade = int(m.group(1)) * 10 if len(m.group(1)) == 3 else int(m.group(1))
                    return (decade, decade + 99)
                start, end = int(m.group(1)), int(m.group(2))
                if 800 <= start <= 2100 and start <= end:
                    return (start, end)

        # ── 2. Ordinal-digit century: "19th century", "18th-century" ────
        m = re.search(r'(\d{1,2})(?:st|nd|rd|th)[- ]century', query, re.IGNORECASE)
        if m:
            c = int(m.group(1))
            if 1 <= c <= 21:
                return ((c - 1) * 100 + 1, c * 100)

        # ── 3. Ordinal-word century: "nineteenth century" ────────────────
        word_pattern = '|'.join(re.escape(w) for w in self._CENTURY_WORDS)
        m = re.search(rf'({word_pattern})[- ]century', query, re.IGNORECASE)
        if m:
            c = self._CENTURY_WORDS[m.group(1).lower()]
            return ((c - 1) * 100 + 1, c * 100)

        return None

    def _extract_occupations(self, query: str) -> List[str]:
        q = query.lower()
        return [occ for occ, terms in self._OCCUPATIONS.items()
                if any(t in q for t in terms)]

    def _detect_gender(self, query: str) -> Optional[str]:
        """Detect explicit gender filter in the query."""
        q = query.lower()
        female_terms = ['women', 'woman', 'female', 'ladies', 'lady', 'girls', 'girl']
        if any(t in q for t in female_terms):
            return 'female'
        if re.search(r'\b(?:men|man|male|males|gentlemen)\b', q):
            return 'male'
        return None

    def _detect_reverse_query(self, query: str) -> Optional[Dict]:
        q = query.lower().strip()
        # ── Died in X ────────────────────────────────────────────
        death_pats = [
            r'who (?:died|passed away|perished) (?:in|at|near) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'(?:which|what) (?:\w+ )?people (?:died|perished) (?:in|at) ([a-zA-Z\s]+)',
            r'people (?:who|that) died (?:in|at) ([a-zA-Z\s]+)',
        ]
        # ── Born in / FROM / native of X ─────────────────────────
        # "people from <place>" means people who ORIGINATE there (born), NOT
        # people who merely died there — so "from"/"native of" map to born_in.
        birth_pats = [
            r'who (?:was|were) born (?:in|at|near) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'(?:which|what) (?:\w+ )?people (?:was|were) born (?:in|at) ([a-zA-Z\s]+)',
            r'people born (?:in|at) ([a-zA-Z\s]+)',
            r'(?:famous|notable|historical|well[ -]known|important|prominent|great) '
            r'(?:people|persons|figures|names|individuals) '
            r'(?:from|native to|originally from) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'(?:people|persons|figures|writers|poets|artists|politicians|soldiers|clergy|individuals) '
            r'(?:from|native to|originally from) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'who (?:was|were|are|is) (?:from|a native of|originally from) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'native[s]? of ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'\bpeople from ([a-z][a-zA-Z\s,]+?)(?:\?|$|\.)',
        ]
        # ── Lived in / associated with X (born OR died there) ─────
        lived_pats = [
            r'who (?:lived|resided|settled|worked) (?:in|at|near|around) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'people (?:who )?(?:lived|resided|settled|worked) (?:in|at) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'(?:people|persons|figures|writers|poets|artists|politicians|soldiers|clergy|names) '
            r'(?:in|of) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'(?:famous|notable|historical) (?:people|persons|figures|names) '
            r'(?:in|of|associated with) ([a-zA-Z\s,]+?)(?:\?|$|\.)',
            r'associated with ([a-zA-Z\s,]+?)(?:\?|$)',
            # "people in Dublin", simple form
            r'\bpeople in ([a-z][a-zA-Z\s,]+?)(?:\?|$|\.)',
        ]
        for pat in death_pats:
            m = re.search(pat, q)
            if m:
                loc = m.group(m.lastindex).strip('?!., ')
                return {'type': 'reverse_death', 'location': loc}
        for pat in birth_pats:
            m = re.search(pat, q)
            if m:
                loc = m.group(m.lastindex).strip('?!., ')
                return {'type': 'reverse_birth', 'location': loc}
        for pat in lived_pats:
            m = re.search(pat, q)
            if m:
                loc = m.group(m.lastindex).strip('?!., ')
                if len(loc) >= 3:   # avoid false positives on short fragments
                    return {'type': 'lived_in', 'location': loc}
        return None

    def _llm_classify(self, query: str) -> Dict:
        system_prompt = """You are a query classifier for an Irish historical knowledge system.

VRTI-KG is a BIOGRAPHICAL database: it contains Irish historical PEOPLE (Dictionary of Irish
Biography), birth/death dates and places, and Irish geographic place data.
It does NOT contain information about events, wars, famines, movements, or general history.

Return ONLY a JSON object with these exact keys:
{
  "needs_vrti": true/false,
  "entity_names": ["Full Name"],
  "entity_type": "person" | "place" | "temporal" | "general",
  "era_keywords": [],
  "confidence": 0.0-1.0
}

CRITICAL — entity_names extraction:
- Extract the full name of ANY specific person mentioned in the query.
- ALSO extract the name of ANY specific Irish PLACE mentioned (town, townland,
  village, parish, county, etc.) and set entity_type: "place". The place name
  MUST go in entity_names — do not leave it empty.
- Person examples:
  "Who was Michael Collins?" → entity_names: ["Michael Collins"], entity_type: "person"
  "Tell me about Grace O'Malley" → entity_names: ["Grace O'Malley"], entity_type: "person"
  "Describe Daniel O'Connell's political career" → entity_names: ["Daniel O'Connell"], entity_type: "person"
  "What was Patrick Pearse's role in 1916?" → entity_names: ["Patrick Pearse"], entity_type: "person"
  "Life of W.B. Yeats" → entity_names: ["W.B. Yeats"], entity_type: "person"
- Place examples (extract the place into entity_names):
  "Tell me about Malahide" → entity_names: ["Malahide"], entity_type: "place"
  "Tell me about Ferrybank" → entity_names: ["Ferrybank"], entity_type: "place"
  "History of Dublin" → entity_names: ["Dublin"], entity_type: "place"
  "What is the history of Kilkenny?" → entity_names: ["Kilkenny"], entity_type: "place"
  "Where is Ringaskiddy?" → entity_names: ["Ringaskiddy"], entity_type: "place"
- No specific entity:
  "Who were the leaders of the Easter Rising?" → entity_names: [] (no specific person named)
  "19th century Irish poets" → entity_names: [] (no specific person named)

Set needs_vrti = TRUE when:
- A specific person is named (any of the examples above)
- A specific Irish place is named ("Tell me about Malahide")
- Asking for people by attribute ("19th century Irish poets", "women born in Dublin")
- Questions about what someone did, their role, their life, their career

Set needs_vrti = FALSE for:
- Pure event questions with no specific person named ("what was the Easter Rising")
- Conceptual questions ("what is Irish culture", "how did the troubles start")
- Questions about unnamed groups during events ("who were the leaders of X" with no name given)
- Questions about Ireland's economy, politics, or culture in general

IMPORTANT: The Great Famine, Easter Rising, War of Independence, Celtic Tiger, Troubles are
EVENTS — they do NOT need VRTI unless a SPECIFIC NAMED PERSON is also mentioned."""

        try:
            resp = self.llm.generate(
                prompt=f'Query: "{query}"\n\nJSON only:',
                system_prompt=system_prompt,
                temperature=0.0,
                max_tokens=300
            )
            # Try to extract JSON from the response — handle code blocks and plain JSON
            # Strategy 1: find a JSON object (possibly nested) via balanced-brace search
            data = self._extract_json(resp)
            if data:
                return data
        except Exception as exc:
            print(f"[QueryAnalysisAgent] LLM classify failed: {exc}")
        return {'needs_vrti': False, 'entity_names': [], 'era_keywords': [], 'confidence': 0.0}

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict]:
        """Robustly extract a JSON object from an LLM response string."""
        # Strip markdown code fences if present
        text = re.sub(r'```(?:json)?\s*', '', text).strip()
        # Find the first '{' and match to its closing '}'
        start = text.find('{')
        if start == -1:
            return None
        depth, end = 0, -1
        for i, ch in enumerate(text[start:], start):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            return None
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None


# ─────────────────────────────────────────────────────────────
#  Agent 2 – SPARQL Generation
# ─────────────────────────────────────────────────────────────

SPARQL_PREFIXES = """PREFIX crm: <http://erlangen-crm.org/current/>
PREFIX vrti: <https://www.w3id.org/virtual-treasury/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
PREFIX vrtivocab: <https://www.w3id.org/virtual-treasury/vocabulary#>"""

SPARQL_DIB   = "<https://kg.virtualtreasury.ie/graph/DIB-v1>"
SPARQL_PLACES = "<https://kg.virtualtreasury.ie/graph/present-day-places-v1>"


class SPARQLGenerationAgent:
    """
    Generates optimised SPARQL queries using a reasoning LLM (qwen-qwq-32b).

    Key capability additions vs. old generator:
    - ?birthYear / ?deathYear extracted from birth/death events
    - Date range FILTER using SUBSTR(STR(?date), 1, 4) year comparison
    - OR-logic filter that matches era OR floruit OR birth year
    - Occupation-aware prompting (VRTI lacks occupation data → use era/date)
    """

    def __init__(self, llm: GroqLLM):
        self.llm = llm
        self.name = "SPARQLGenerationAgent"

    # ── public API ────────────────────────────────────────────

    def generate(self, query: str, intent: QueryIntent, max_results: int = 20) -> AgentResult:
        t0 = time.time()
        try:
            result = self._generate_sparql(query, intent, max_results)
            return AgentResult(self.name, True, result, time.time() - t0)
        except Exception as exc:
            print(f"[SPARQLGenerationAgent] Error: {exc}")
            fallback = self.get_fallback_query(max_results)
            return AgentResult(self.name, False, fallback, time.time() - t0, str(exc))

    def get_fallback_query(self, limit: int = 20) -> Dict:
        """Comprehensive fallback query returned when generation fails."""
        q = f"""{SPARQL_PREFIXES}

SELECT ?person ?fullName ?gender ?era ?century
       ?birthYear ?birthYearEarly ?deathYear ?deathYearEarly
       ?floruitLower ?floruitUpper ?wikidata ?dib
       (GROUP_CONCAT(DISTINCT ?birthPlace; separator=", ") AS ?birthPlaces)
       (GROUP_CONCAT(DISTINCT ?deathPlace; separator=", ") AS ?deathPlaces)
FROM {SPARQL_DIB}
FROM {SPARQL_PLACES}
WHERE {{
    ?person a crm:E21_Person ;
            crm:P1_is_identified_by ?nameResource .
    ?nameResource crm:P2_has_type vrti:Name ;
                  rdfs:label ?fullName .
    OPTIONAL {{ ?person crm:P2_has_type ?gender }}
    OPTIONAL {{ ?person vrti:VRTI_ERA ?era }}
    OPTIONAL {{ ?person vrti:century  ?century }}
    OPTIONAL {{ ?person owl:sameAs ?wikidata }}
    OPTIONAL {{ ?person crm:P71i_is_listed_in ?dib }}
    OPTIONAL {{
        ?birthEvent a crm:E67_Birth ;
                    crm:P98_brought_into_life ?person .
        OPTIONAL {{
            ?birthEvent crm:P4_has_time-span ?birthSpan .
            ?birthSpan crm:P82b_end_of_the_end ?birthYear .
            OPTIONAL {{ ?birthSpan crm:P82a_begin_of_the_begin ?birthYearEarly . }}
        }}
        OPTIONAL {{
            ?birthEvent crm:P7_took_place_at ?birthPlaceRes .
            GRAPH {SPARQL_PLACES} {{
                ?birthPlaceRes rdfs:label ?birthPlace .
                FILTER(LANG(?birthPlace) = "en")
            }}
        }}
    }}
    OPTIONAL {{
        ?deathEvent a crm:E69_Death ;
                    crm:P93_took_out_of_existence ?person .
        OPTIONAL {{
            ?deathEvent crm:P4_has_time-span ?deathSpan .
            ?deathSpan crm:P82b_end_of_the_end ?deathYear .
            OPTIONAL {{ ?deathSpan crm:P82a_begin_of_the_begin ?deathYearEarly . }}
        }}
        OPTIONAL {{
            ?deathEvent crm:P7_took_place_at ?deathPlaceRes .
            GRAPH {SPARQL_PLACES} {{
                ?deathPlaceRes rdfs:label ?deathPlace .
                FILTER(LANG(?deathPlace) = "en")
            }}
        }}
    }}
    OPTIONAL {{
        ?floruitEvent crm:P2_has_type vrti:Floruit ;
                      crm:P4_has_time-span ?floruitSpan ;
                      (crm:P12_occurred_in_the_presence_of | crm:P11_had_participant) ?person .
        ?floruitSpan crm:P81a_end_of_the_begin ?floruitLower ;
                     crm:P82b_end_of_the_end ?floruitUpper .
    }}
}}
GROUP BY ?person ?fullName ?gender ?era ?century
         ?birthYear ?birthYearEarly ?deathYear ?deathYearEarly
         ?floruitLower ?floruitUpper ?wikidata ?dib
LIMIT {limit}"""
        return {'query': q, 'explanation': 'Comprehensive fallback query (all people with full attributes)'}

    # ── private helpers ───────────────────────────────────────

    def _generate_sparql(self, query: str, intent: QueryIntent, max_results: int) -> Dict:
        system_prompt = self._build_system_prompt()
        user_prompt   = self._build_user_prompt(query, intent, max_results)

        response = self.llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.0,
            max_tokens=1800
        )
        return self._extract_query(response, max_results)

    def _build_system_prompt(self) -> str:
        return f"""You are an expert SPARQL engineer for the VRTI-KG (Virtual Treasury Knowledge Graph of Ireland).
You write precise, efficient SPARQL queries against a Virtuoso endpoint.

## Namespace Prefixes (always include all of these):
{SPARQL_PREFIXES}
PREFIX dct: <http://purl.org/dc/terms/>
PREFIX vrtivocab: <https://www.w3id.org/virtual-treasury/vocabulary#>

## Graphs:
- {SPARQL_DIB}  — Dictionary of Irish Biography (persons, bio facts)
- {SPARQL_PLACES} — Irish geographic places

## VERIFIED Key Properties (use EXACTLY as shown):
| Property | Purpose |
|---|---|
| crm:E21_Person | Person entity class |
| crm:P1_is_identified_by → crm:P2_has_type vrti:Name → rdfs:label | Full name |
| vrti:VRTI_ERA | Era URI — 4 values: vrtivocab:Medieval-400-1499, vrtivocab:Early-Modern-1500-1749, vrtivocab:Modern-1750-1922, vrtivocab:Modern-Post-1922 |
| vrti:century | PREFERRED for date ranges — URI like <https://kg.virtualtreasury.ie/century/c19> |
| crm:P2_has_type vrti:Male / vrti:Female | Gender filter |
| owl:sameAs | Wikidata URI (links to external biographical data) |
| crm:P71i_is_listed_in | DIB entry URI (authoritative biography link) |
| crm:E67_Birth + crm:P98_brought_into_life | Birth event → person |
| crm:E69_Death + crm:P93_took_out_of_existence | Death event → person |
| crm:P4_has_time-span → crm:P82b_end_of_the_end | Latest possible date (ISO string) |
| crm:P4_has_time-span → crm:P82a_begin_of_the_begin | Earliest possible date — use for uncertain/circa dates |
| crm:P7_took_place_at → rdfs:label (in places graph) | Birth/death place name |
| vrti:Floruit + (P12/P11) | Active-period event → person (key for medieval figures) |
| crm:P81a_end_of_the_begin / crm:P82b_end_of_the_end | Floruit lower / upper bound |

## VERIFIED Era URI values (CONTAINS matches):
- "medieval"    matches  vrtivocab:Medieval-400-1499
- "early-modern" matches vrtivocab:Early-Modern-1500-1749
- "modern"      matches  vrtivocab:Modern-1750-1922  AND  vrtivocab:Modern-Post-1922
- "post-1922"   matches  vrtivocab:Modern-Post-1922

## COMPREHENSIVE BASE TEMPLATE (always start from this):
```sparql
{SPARQL_PREFIXES}
PREFIX vrtivocab: <https://www.w3id.org/virtual-treasury/vocabulary#>

SELECT ?person ?fullName ?gender ?era ?century ?birthYear ?birthYearEarly ?deathYear ?deathYearEarly ?floruitLower ?floruitUpper ?wikidata ?dib
       (GROUP_CONCAT(DISTINCT ?birthPlace; separator=", ") AS ?birthPlaces)
       (GROUP_CONCAT(DISTINCT ?deathPlace; separator=", ") AS ?deathPlaces)
FROM {SPARQL_DIB}
FROM {SPARQL_PLACES}
WHERE {{
    ?person a crm:E21_Person ;
            crm:P1_is_identified_by ?nameResource .
    ?nameResource crm:P2_has_type vrti:Name ;
                  rdfs:label ?fullName .

    OPTIONAL {{ ?person crm:P2_has_type ?gender }}
    OPTIONAL {{ ?person vrti:VRTI_ERA ?era }}
    OPTIONAL {{ ?person vrti:century  ?century }}
    OPTIONAL {{ ?person owl:sameAs ?wikidata }}
    OPTIONAL {{ ?person crm:P71i_is_listed_in ?dib }}

    # ── Birth year (with uncertainty range) + place ──────────
    OPTIONAL {{
        ?birthEvent a crm:E67_Birth ;
                    crm:P98_brought_into_life ?person .
        OPTIONAL {{
            ?birthEvent crm:P4_has_time-span ?birthSpan .
            ?birthSpan crm:P82b_end_of_the_end ?birthYear .
            OPTIONAL {{ ?birthSpan crm:P82a_begin_of_the_begin ?birthYearEarly . }}
        }}
        OPTIONAL {{
            ?birthEvent crm:P7_took_place_at ?birthPlaceRes .
            GRAPH {SPARQL_PLACES} {{
                ?birthPlaceRes rdfs:label ?birthPlace .
                FILTER(LANG(?birthPlace) = "en")
            }}
        }}
    }}

    # ── Death year (with uncertainty range) + place ──────────
    OPTIONAL {{
        ?deathEvent a crm:E69_Death ;
                    crm:P93_took_out_of_existence ?person .
        OPTIONAL {{
            ?deathEvent crm:P4_has_time-span ?deathSpan .
            ?deathSpan crm:P82b_end_of_the_end ?deathYear .
            OPTIONAL {{ ?deathSpan crm:P82a_begin_of_the_begin ?deathYearEarly . }}
        }}
        OPTIONAL {{
            ?deathEvent crm:P7_took_place_at ?deathPlaceRes .
            GRAPH {SPARQL_PLACES} {{
                ?deathPlaceRes rdfs:label ?deathPlace .
                FILTER(LANG(?deathPlace) = "en")
            }}
        }}
    }}

    # ── Floruit dates (PRIMARY for medieval figures) ─────────
    OPTIONAL {{
        ?floruitEvent crm:P2_has_type vrti:Floruit ;
                      crm:P4_has_time-span ?floruitSpan ;
                      (crm:P12_occurred_in_the_presence_of | crm:P11_had_participant) ?person .
        ?floruitSpan crm:P81a_end_of_the_begin ?floruitLower ;
                     crm:P82b_end_of_the_end ?floruitUpper .
    }}

    # ── FILTER / REQUIRED TRIPLES BASED ON QUERY ─────────────
    [INSERT FILTERS OR REQUIRED TRIPLES HERE]
}}
GROUP BY ?person ?fullName ?gender ?era ?century ?birthYear ?birthYearEarly ?deathYear ?deathYearEarly ?floruitLower ?floruitUpper ?wikidata ?dib
ORDER BY ?fullName
LIMIT N
```

## FILTER / REQUIRED TRIPLE PATTERNS (copy and adapt):

### By person name:
FILTER(CONTAINS(LCASE(?fullName), "wilde"))

### By era string (CONTAINS on actual era URI values):
FILTER(CONTAINS(LCASE(STR(?era)), "medieval"))     # Medieval 400-1499
FILTER(CONTAINS(LCASE(STR(?era)), "early-modern"))  # 1500-1749
FILTER(CONTAINS(LCASE(STR(?era)), "modern"))        # 1750-1922 (and post-1922)
FILTER(CONTAINS(LCASE(STR(?era)), "post-1922"))     # post 1922 only

### By century — PREFERRED for 19th-century / year-range queries:
?person vrti:century <https://kg.virtualtreasury.ie/century/c19> .   # 19th century
?person vrti:century <https://kg.virtualtreasury.ie/century/c18> .   # 18th century
?person vrti:century <https://kg.virtualtreasury.ie/century/c20> .   # 20th century

### By year range 1800–1900 (century property is primary, birth year as fallback):
{{
    ?person vrti:century <https://kg.virtualtreasury.ie/century/c19> .
}} UNION {{
    ?birthEvent a crm:E67_Birth ;
                crm:P98_brought_into_life ?person ;
                crm:P4_has_time-span ?bSpan .
    ?bSpan crm:P82b_end_of_the_end ?byVal .
    FILTER(SUBSTR(STR(?byVal), 1, 4) >= "1800" && SUBSTR(STR(?byVal), 1, 4) <= "1900")
}}

### By gender (required triple — goes OUTSIDE OPTIONAL):
?person crm:P2_has_type <https://www.w3id.org/virtual-treasury/ontology#Female> .
?person crm:P2_has_type <https://www.w3id.org/virtual-treasury/ontology#Male> .

### Lived in place (born OR died there — UNION pattern):
{{
    ?birthEvent a crm:E67_Birth ;
                crm:P98_brought_into_life ?person ;
                crm:P7_took_place_at ?assocPlace .
}} UNION {{
    ?deathEvent a crm:E69_Death ;
                crm:P93_took_out_of_existence ?person ;
                crm:P7_took_place_at ?assocPlace .
}}
GRAPH {SPARQL_PLACES} {{
    ?assocPlace rdfs:label ?assocLabel .
    FILTER(LANG(?assocLabel) = "en")
    FILTER(CONTAINS(LCASE(?assocLabel), "cork"))
}}

### By birth place only:
?birthEvent a crm:E67_Birth ;
            crm:P98_brought_into_life ?person ;
            crm:P7_took_place_at ?birthPlaceR .
GRAPH {SPARQL_PLACES} {{
    ?birthPlaceR rdfs:label ?bpLabel .
    FILTER(LANG(?bpLabel) = "en")
    FILTER(CONTAINS(LCASE(?bpLabel), "dublin"))
}}

### By death place only:
?deathEvent a crm:E69_Death ;
            crm:P93_took_out_of_existence ?person ;
            crm:P7_took_place_at ?deathPlaceR .
GRAPH {SPARQL_PLACES} {{
    ?deathPlaceR rdfs:label ?dpLabel .
    FILTER(LANG(?dpLabel) = "en")
    FILTER(CONTAINS(LCASE(?dpLabel), "cork"))
}}

## IMPORTANT RULES:
1. ALWAYS include ?birthYear, ?birthYearEarly, ?deathYear, ?deathYearEarly, ?century in SELECT
2. For century queries use: ?person vrti:century <https://kg.virtualtreasury.ie/century/cNN>
3. For date ranges use century property first; SUBSTR birth year as fallback
4. SUBSTR(STR(?date), 1, 4) extracts the 4-digit year; string comparison is safe: "1800" < "1900"
5. BOUND(?var) checks if OPTIONAL variable has a value
6. Era CONTAINS must match actual URI substrings: medieval, early-modern, modern, post-1922
7. VRTI does NOT have occupation/profession data — use era/century/date range instead
8. Gender URIs: vrti:Female = <https://www.w3id.org/virtual-treasury/ontology#Female>
9. Gender and century are REQUIRED triples (not OPTIONAL) — place them before OPTIONAL blocks
10. GROUP BY must include ?century, ?birthYearEarly, ?deathYearEarly if selected
11. For medieval figures: also include floruit (?floruitLower, ?floruitUpper) — primary date evidence when birth/death unknown
12. Return ONLY the SPARQL in a ```sparql``` block followed by a one-line explanation

"""

    def _build_user_prompt(self, query: str, intent: QueryIntent, max_results: int) -> str:
        hints = []

        if intent.year_range:
            s, e = intent.year_range
            era_hint = self._year_to_era_keyword(s)
            centuries = years_to_centuries(s, e)
            if len(centuries) == 1:
                c = centuries[0]
                century_clause = (
                    f'?person vrti:century <{century_uri(c)}> .'
                )
            else:
                uris = " ".join(f'<{century_uri(c)}>' for c in centuries)
                century_clause = f'?person vrti:century ?cval . FILTER(?cval IN ({uris}))'
            hints.append(f"YEAR RANGE DETECTED: {s}–{e} (centuries: {centuries})")
            hints.append(
                f'Use century property (REQUIRED triple, not OPTIONAL):\n'
                f'  {century_clause}\n'
                f'  # Also allow birth year fallback using UNION:\n'
                f'  # {{ {century_clause} }} UNION {{\n'
                f'  #   ?birthEvent a crm:E67_Birth ; crm:P98_brought_into_life ?person ;\n'
                f'  #               crm:P4_has_time-span ?bsR . ?bsR crm:P82b_end_of_the_end ?byR .\n'
                f'  #   FILTER(SUBSTR(STR(?byR),1,4) >= "{s}" && SUBSTR(STR(?byR),1,4) <= "{e}")\n'
                f'  # }}'
            )
            # Keep era as additional fallback
            hints.append(
                f'ERA FALLBACK: FILTER(CONTAINS(LCASE(STR(?era)), "{era_hint}"))'
            )

        if intent.era_keywords:
            for era_kw in intent.era_keywords:
                # Map common user terms to VRTI era substrings
                kw = era_kw.lower()
                if '19' in kw or 'victorian' in kw:
                    kw = 'modern'
                elif '18' in kw or 'georgian' in kw or 'enlightenment' in kw:
                    kw = 'modern'
                elif '17' in kw:
                    kw = 'early-modern'
                elif 'mediev' in kw:
                    kw = 'medieval'
                hints.append(f'ERA FILTER: FILTER(CONTAINS(LCASE(STR(?era)), "{kw}"))')

        if intent.gender_filter:
            g_uri = GENDER_URI.get(intent.gender_filter.lower(), '')
            if g_uri:
                hints.append(
                    f'GENDER REQUIRED TRIPLE (put BEFORE OPTIONAL blocks):\n'
                    f'  ?person crm:P2_has_type <{g_uri}> .'
                )

        if intent.location:
            loc = intent.location.lower().replace('"', '')
            pqt = intent.place_query_type or 'lived_in'
            if pqt == 'born_in':
                hints.append(
                    f'BORN IN PLACE — required triples:\n'
                    f'  ?birthEvent a crm:E67_Birth ; crm:P98_brought_into_life ?person ;\n'
                    f'              crm:P7_took_place_at ?bpRes .\n'
                    f'  GRAPH {SPARQL_PLACES} {{\n'
                    f'      ?bpRes rdfs:label ?bpLbl . FILTER(LANG(?bpLbl) = "en")\n'
                    f'      FILTER(CONTAINS(LCASE(?bpLbl), "{loc}"))\n'
                    f'  }}'
                )
            elif pqt == 'died_in':
                hints.append(
                    f'DIED IN PLACE — required triples:\n'
                    f'  ?deathEvent a crm:E69_Death ; crm:P93_took_out_of_existence ?person ;\n'
                    f'              crm:P7_took_place_at ?dpRes .\n'
                    f'  GRAPH {SPARQL_PLACES} {{\n'
                    f'      ?dpRes rdfs:label ?dpLbl . FILTER(LANG(?dpLbl) = "en")\n'
                    f'      FILTER(CONTAINS(LCASE(?dpLbl), "{loc}"))\n'
                    f'  }}'
                )
            else:
                hints.append(
                    f'LIVED IN PLACE (born OR died — UNION pattern):\n'
                    f'  {{ ?birthEvent a crm:E67_Birth ; crm:P98_brought_into_life ?person ;\n'
                    f'               crm:P7_took_place_at ?assocPlace . }}\n'
                    f'  UNION\n'
                    f'  {{ ?deathEvent a crm:E69_Death ; crm:P93_took_out_of_existence ?person ;\n'
                    f'               crm:P7_took_place_at ?assocPlace . }}\n'
                    f'  GRAPH {SPARQL_PLACES} {{\n'
                    f'      ?assocPlace rdfs:label ?aLbl . FILTER(LANG(?aLbl) = "en")\n'
                    f'      FILTER(CONTAINS(LCASE(?aLbl), "{loc}"))\n'
                    f'  }}'
                )

        if intent.entity_names:
            for name in intent.entity_names[:2]:
                name_lower = name.lower()
                # Use FULL name for precision — avoids returning unrelated people with same surname
                hints.append(f'NAME FILTER (use full name for precision): FILTER(CONTAINS(LCASE(?fullName), "{name_lower}"))')
                # For multi-word names, provide an AND-logic alternative for maximum accuracy
                if ' ' in name:
                    parts = name_lower.split()
                    and_filter = ' && '.join(f'CONTAINS(LCASE(?fullName), "{p}")' for p in parts)
                    hints.append(f'  # More precise AND filter: FILTER({and_filter})')
                    surname = parts[-1]
                    hints.append(f'  # Surname-only fallback (if full-name match returns 0 results): FILTER(CONTAINS(LCASE(?fullName), "{surname}"))')

        if intent.occupation_keywords:
            hints.append(
                f"OCCUPATION: {intent.occupation_keywords} — VRTI has no occupation field; "
                "use era/century/date range to approximate."
            )

        hint_block = "\n".join(f"  • {h}" for h in hints) if hints else "  • General biographical query — no specific filter needed"

        return f"""Generate the COMPREHENSIVE SPARQL query for this question:

Question: "{query}"

Query intelligence hints:
{hint_block}

Requirements:
- Start from the comprehensive template (ALL optional blocks MANDATORY)
- Include ?century in SELECT alongside ?era
- Include ?birthYear and ?deathYear in SELECT and OPTIONAL blocks
- Required triples (gender, century, place) go BEFORE the OPTIONAL blocks
- Apply the appropriate FILTER / required triples from the hints above
- GROUP BY must include ?century
- LIMIT {max_results}

Output the SPARQL in a ```sparql``` block, then one sentence of explanation."""

    def _year_to_era_keyword(self, year: int) -> str:
        """
        Map a year to a substring that matches the actual VRTI_ERA URI values:
          Medieval-400-1499, Early-Modern-1500-1749, Modern-1750-1922, Modern-Post-1922
        These strings are used in CONTAINS() FILTER against the era URI.
        """
        if year < 1500:  return "medieval"        # matches "Medieval-400-1499"
        if year < 1750:  return "early-modern"    # matches "Early-Modern-1500-1749"
        if year < 1923:  return "modern"          # matches "Modern-1750-1922"
        return "post-1922"                         # matches "Modern-Post-1922"

    def _extract_query(self, response: str, limit: int) -> Dict:
        try:
            m = re.search(r'```sparql\s*\n(.*?)\n```', response, re.DOTALL)
            if m:
                query = m.group(1).strip()
                expl_m = re.search(r'```\s*\n\s*(.+)', response)
                explanation = expl_m.group(1).strip() if expl_m else "SPARQL query generated"
                if 'SELECT' in query and 'WHERE' in query:
                    print(f"[SPARQLGenerationAgent] Generated {len(query)}-char query")
                    return {'query': query, 'explanation': explanation}
        except Exception as exc:
            print(f"[SPARQLGenerationAgent] Extraction error: {exc}")
        return self.get_fallback_query(limit)


# ─────────────────────────────────────────────────────────────
#  Agent 5 – Synthesis
# ─────────────────────────────────────────────────────────────

class SynthesisAgent:
    """
    Generates the final, well-cited answer from all retrieved contexts.
    Uses the best conversational model (llama-3.3-70b-versatile or equivalent).
    Adapts its synthesis style based on the detected QueryIntent.
    """

    def __init__(self, llm: GroqLLM):
        self.llm = llm
        self.name = "SynthesisAgent"

    # ── public API ────────────────────────────────────────────

    def synthesize(self, question: str, contexts: List[Dict], intent: QueryIntent) -> AgentResult:
        t0 = time.time()
        try:
            result = self._generate(question, contexts, intent)
            return AgentResult(self.name, True, result, time.time() - t0)
        except Exception as exc:
            return AgentResult(self.name, False,
                               {"answer": f"Error generating answer: {exc}", "citations": []},
                               time.time() - t0, str(exc))

    # ── private helpers ───────────────────────────────────────

    # Query types that are about events / concepts, not individual people
    _EVENT_TYPES = {'general', 'temporal', 'place'}

    def _is_event_or_concept_query(self, intent: QueryIntent) -> bool:
        """Return True when the answer should be a narrative explanation, not a biography."""
        # Explicit event query type with no specific named person
        if intent.query_type == 'general' and not intent.entity_names:
            return True
        # Place-level queries (history of Dublin, etc.)
        if intent.query_type == 'place' and not intent.entity_names:
            return True
        return False

    def _generate(self, question: str, contexts: List[Dict], intent: QueryIntent) -> Dict:
        # Grounding guard: if nothing was retrieved (e.g. VRTI-only mode and the
        # question isn't covered by the Knowledge Graph), say so instead of
        # answering from the model's general knowledge — keeps answers grounded.
        if not contexts:
            if intent.occupation_keywords:
                occ = ', '.join(intent.occupation_keywords)
                msg = (
                    f"I couldn't find people matching that occupation "
                    f"({occ}) in the VRTI Knowledge Graph. VRTI / the Dictionary "
                    f"of Irish Biography isn't indexed by profession, so "
                    f"occupation searches rely on external links that don't cover "
                    f"every figure. Please enable **Wikipedia Ireland** in the "
                    f"sidebar for occupation-based questions, or search for a "
                    f"specific person, place, or time period instead."
                )
            else:
                msg = (
                    "I couldn't find anything on this in the selected reference "
                    "sources. The VRTI Knowledge Graph covers Irish people "
                    "(Dictionary of Irish Biography) and places — for events, "
                    "concepts or broader history, enable **Wikipedia Ireland** in "
                    "the sidebar, or try rephrasing your question."
                )
            return {'answer': msg, 'citations': [], 'num_contexts_used': 0}
        # Build numbered context block
        context_parts = []
        citations = []
        for i, ctx in enumerate(contexts[:10], 1):
            context_parts.append(f"[{i}] {ctx['text']}")
            citations.append({
                'id': f'[{i}]',
                'source': ctx.get('source_title', 'Unknown'),
                'url': ctx.get('source_url', ''),
                'vrti_uri': ctx.get('vrti_uri', ''),
                'portrait_url': ctx.get('portrait_url', ''),
                'relevance_score': ctx.get('combined_score', 0.0),
                'source_type': ctx.get('source_type', 'wikipedia')
            })

        combined_context = "\n\n".join(context_parts)
        is_event = self._is_event_or_concept_query(intent)
        system_prompt = self._build_system_prompt(intent, is_event=is_event)

        # ── Branch: event/concept query ──────────────────────────────────────
        if is_event:
            user_prompt = f"""References:

{combined_context}

---
Write a scholarly account answering: {question}

Draw only from the numbered references above. Use [N] citations inline after specific facts.
Do not use the words "sources", "references", "VRTI-KG", "DIB", or include any URLs in your answer."""

        # ── Branch: person / biographical query ─────────────────────────────
        else:
            # Person-focus hint — keeps LLM on the right individual
            focus_stmt = ""
            if intent.entity_names and intent.query_type not in ('place', 'temporal'):
                names_str = ", ".join(intent.entity_names[:2])
                focus_stmt = (
                    f"\n\nIMPORTANT — PERSON FOCUS: This question is specifically about "
                    f"**{names_str}**. Answer only about this person. "
                    f"Completely ignore any source entries about different people who happen "
                    f"to share the same surname or a similar name."
                )

            # Label VRTI vs Wikipedia sources
            vrti_indices = [str(i+1) for i, ctx in enumerate(contexts[:10])
                            if 'vrti' in ctx.get('source_type', '')]
            wiki_indices = [str(i+1) for i, ctx in enumerate(contexts[:10])
                            if 'vrti' not in ctx.get('source_type', '')]
            source_guide = ""
            if vrti_indices:
                source_guide += (f"\nDictionary of Irish Biography / VRTI-KG sources "
                                 f"(PRIMARY — use these first): [{', '.join(vrti_indices)}]")
            if wiki_indices:
                source_guide += (f"\nWikipedia sources "
                                 f"(supplementary narrative context): [{', '.join(wiki_indices)}]")

            # Determine primary (DIB) vs secondary (Wikipedia) reference numbers
            primary_refs   = f"[{', '.join(vrti_indices)}]" if vrti_indices else ""
            secondary_refs = f"[{', '.join(wiki_indices)}]" if wiki_indices else ""
            ref_guidance   = ""
            if primary_refs:
                ref_guidance += f"\nPrimary biographical references (highest authority): {primary_refs}"
            if secondary_refs:
                ref_guidance += f"\nSupplementary narrative references: {secondary_refs}"

            user_prompt = f"""References:

{combined_context}

---
{ref_guidance}{focus_stmt}

Write a scholarly biographical account answering: {question}

Draw only from the numbered references above. Lead with facts from the primary references.
Use [N] citations inline after specific facts — sparingly, not after every clause.
Do not use the words "sources", "references", "VRTI-KG", "DIB", or include any URLs in your answer."""

        answer = self.llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=2048,
        )

        return {
            'answer': answer,
            'citations': citations,
            'num_contexts_used': len(context_parts)
        }

    def _build_system_prompt(self, intent: QueryIntent, is_event: bool = False) -> str:
        """Build a synthesis system prompt tailored to the query type."""

        # ── Event / concept / place narrative prompt ─────────────────────────
        if is_event:
            return """You are a distinguished Irish historian writing for an academic reference publication.
Your answers are authoritative, precise, and read as polished scholarly prose — not as a summary of retrieved data.

GROUNDING RULE: Every factual claim must be drawn from the numbered references [1], [2], … supplied below.
Do not add any fact that does not appear in those references. If a detail is absent, omit it or note briefly that it is not recorded.

STYLE:
• Write in fluent, authoritative academic prose — paragraphs that flow naturally
• Never use bullet points or numbered lists in the answer body
• Never refer to "the sources", "source [1]", or any retrieval infrastructure — just place the citation inline: [N]
• Do not include any URLs, URIs, or hyperlinks in the answer
• Cover: historical context, causes, chronology, key figures, consequences, and lasting significance
• Aim for 4–6 paragraphs, each advancing the narrative with new information
• Tone: confident, scholarly, engaging — not mechanical or hedging

PROHIBITED PHRASES (never write any of these):
"the sources", "source [N]", "the provided sources", "VRTI-KG", "knowledge graph",
"DIB", "person record", "not available", "based on my general knowledge",
any URL or URI string"""

        # ── Biographical / person prompt ─────────────────────────────────────
        base = """You are a distinguished Irish historian writing a biographical entry for an academic reference work.
Your writing is authoritative, precise, and reads as polished scholarly prose — not as a data summary.

GROUNDING RULE: Every factual claim must be drawn from the numbered references [1], [2], … supplied below.
Do not add any fact from training memory. If a detail is absent from the references, omit it.
If a reference clearly concerns a different person, ignore it silently — do not mention the discrepancy.

ANSWER STRUCTURE:
• Open with a single strong declarative sentence establishing who this person was and why they matter
• Second paragraph: birth, early life, education, formative influences
• Middle paragraphs: career, key roles, major achievements, historical significance
• Final paragraph: legacy, commemorations, lasting impact
• Aim for 3–5 well-developed paragraphs

STYLE:
• Fluent, authoritative academic prose — each sentence advances the reader's understanding
• Citations [N] appear inline after the specific fact they support — used sparingly, not after every clause
• Never refer to "the sources", "source [N]", "the provided sources", or any retrieval system
• Never include URLs, URIs, or hyperlinks
• Tone: confident, scholarly, direct — as if writing for the Dictionary of National Biography

PROHIBITED PHRASES — never appear in the answer:
"the sources", "source [N]", "the provided sources", "VRTI-KG", "knowledge graph", "DIB",
"person record", "not available", "based on my general knowledge", any URL or URI"""

        # ── Query-type-specific additions ─────────────────────────────────────
        if intent.year_range:
            s, e = intent.year_range
            base += f"""

TEMPORAL SCOPE ({s}–{e}):
Write a cohesive account of the most significant figures from this period.
For each person include: full name, birth/death years, primary occupation, and their most notable contribution.
Arrange chronologically. Lead with the most historically significant individuals."""

        elif intent.occupation_keywords:
            base += f"""

OCCUPATION FOCUS — {', '.join(intent.occupation_keywords).title()}:
Include only figures whose primary career matches this field.
Emphasise professional achievements, major works, and their contribution to Irish cultural or intellectual life.
Group related sub-fields naturally within the prose."""

        elif intent.query_type == 'place':
            base += """

PLACE FOCUS:
Situate the place geographically and historically.
Discuss its significance: administrative, cultural, ecclesiastical, or military as appropriate.
Mention notable persons, events, or institutions associated with it."""

        return base


# ─────────────────────────────────────────────────────────────
#  Orchestrator
# ─────────────────────────────────────────────────────────────

class GraphRAGOrchestrator:
    """
    Coordinates all five agents for end-to-end query answering.

    Model assignment (set by rag_engine.py):
      classifier_llm  → fast model  (llama-3.1-8b-instant)
      sparql_llm      → reasoning   (qwen-qwq-32b)
      synthesis_llm   → best model  (llama-3.3-70b-versatile)
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        vrti_retriever: VRTIKGRetriever,
        reverse_search: WikidataReverseSearch,
        classifier_llm: GroqLLM,
        sparql_llm: GroqLLM,
        synthesis_llm: GroqLLM,
    ):
        self.query_analysis_agent = QueryAnalysisAgent(llm=classifier_llm)
        self.sparql_agent         = SPARQLGenerationAgent(llm=sparql_llm)
        self.synthesis_agent      = SynthesisAgent(llm=synthesis_llm)

        self.retriever      = retriever
        self.vrti_retriever = vrti_retriever
        self.reverse_search = reverse_search

    # ── public API ────────────────────────────────────────────

    def run(
        self,
        question: str,
        top_k: int = 5,
        use_vrti_kg: bool = True,
        use_wikipedia: bool = True,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
        use_community_context: bool = True,
    ) -> Dict:
        """Execute the full multi-agent pipeline and return a response dict."""
        overall_start = time.time()
        agent_results: Dict = {}

        print(f"\n[Orchestrator] ─── Query: '{question[:70]}' ───")

        # ── Agent 1: Query Analysis ───────────────────────────
        print("[Agent 1] QueryAnalysisAgent ▸ analysing intent…")
        ar = self.query_analysis_agent.analyze(question)
        intent: QueryIntent = ar.data
        agent_results['query_analysis'] = {
            'success': ar.success, 'time': f"{ar.execution_time:.3f}s",
            'intent': {
                'type': intent.query_type,
                'year_range': intent.year_range,
                'era_keywords': intent.era_keywords,
                'entity_names': intent.entity_names,
                'occupation_keywords': intent.occupation_keywords,
                'location': intent.location,
                'place_query_type': intent.place_query_type,
                'gender_filter': intent.gender_filter,
                'needs_vrti': intent.needs_vrti,
            }
        }
        print(f"  → type={intent.query_type}, entities={intent.entity_names}, "
              f"year_range={intent.year_range}, location={intent.location}, "
              f"gender={intent.gender_filter}, occupations={intent.occupation_keywords}")

        # ── Agents 2 & 3: SPARQL + KG Retrieval ──────────────
        vrti_results: List[RetrievalResult] = []
        sparql_query_used: Optional[str] = None

        if use_vrti_kg and self.vrti_retriever:
            # ── "How many <surname>s are there?" → grounded VRTI count ──
            _count_surname = _extract_count_surname(question)
            _count_results = (self.vrti_retriever.count_people_by_surname(_count_surname)
                              if _count_surname else [])
            if _count_results:
                print(f"[Agent 2+3] SurnameCount ▸ '{_count_surname}' → "
                      f"{len(_count_results)} grounded count result", flush=True)
                vrti_results = _count_results
                sparql_query_used = self.vrti_retriever.last_query
                agent_results['surname_count'] = {
                    'success': True, 'surname': _count_surname
                }

            elif intent.query_type == 'lived_in' and intent.location:
                vrti_results, sparql_query_used = self._run_lived_in_query(intent, top_k)
                agent_results['lived_in_query'] = {
                    'success': len(vrti_results) > 0,
                    'results_count': len(vrti_results),
                    'location': intent.location
                }

            elif intent.query_type in ('reverse_death', 'reverse_birth'):
                vrti_results, sparql_query_used = self._run_reverse_query(intent, top_k)
                agent_results['reverse_search'] = {
                    'success': len(vrti_results) > 0,
                    'results_count': len(vrti_results)
                }

            elif intent.query_type == 'place':
                # Fire for ANY place query — _run_place_query derives the place
                # name from entity_names, or from the query text if the
                # classifier failed to extract it (which left VRTI place data
                # like Ferrybank unused and answers Wikipedia-only).
                vrti_results, sparql_query_used = self._run_place_query(intent, top_k)
                agent_results['place_query'] = {
                    'success': len(vrti_results) > 0,
                    'results_count': len(vrti_results)
                }

            elif intent.gender_filter and not intent.year_range and not intent.entity_names:
                # Pure gender query (e.g. "show me famous Irish women")
                vrti_results, sparql_query_used = self._run_gender_query(intent, top_k)
                agent_results['gender_query'] = {
                    'success': len(vrti_results) > 0,
                    'results_count': len(vrti_results),
                    'gender': intent.gender_filter
                }

            elif intent.needs_vrti or bool(intent.year_range) or bool(intent.era_keywords) or bool(intent.entity_names) or intent.gender_filter:

                # ── Fast path: specific named-person queries → direct name search ──
                # Bypasses dynamic SPARQL for simple "Who was X?" queries.
                # This is more accurate and avoids returning wrong people with same surname.
                is_simple_person_query = (
                    bool(intent.entity_names)
                    and not intent.year_range
                    and not intent.location
                    and not intent.era_keywords
                    and not intent.gender_filter
                    and intent.query_type not in ('place',)
                )

                if is_simple_person_query:
                    print("[Agent 2+3] DirectNameSearch ▸ named person fast-path…")
                    kg_start = time.time()
                    vrti_results, sparql_query_used = self._run_named_person_query(intent, top_k)
                    agent_results['kg_retrieval'] = {
                        'success': len(vrti_results) > 0,
                        'time': f"{time.time() - kg_start:.3f}s",
                        'results_count': len(vrti_results)
                    }
                    print(f"  → {len(vrti_results)} result(s) from VRTI-KG (name search)")

                elif intent.occupation_keywords and not intent.entity_names:
                    # ── Occupation-first path ──────────────────────────────────────
                    # Ask Wikidata for QIDs of Irish people with this occupation,
                    # then pull full DIB entries from VRTI via owl:sameAs cross-reference.
                    # Runs even WITH a year/era ("teachers in the 19th century") —
                    # _run_occupation_query applies the century filter itself, so we
                    # no longer fall through to a generic era query that ignores the
                    # occupation and returns people who aren't teachers.
                    print(f"[Agent 2+3] OccupationQIDSearch ▸ occupations={intent.occupation_keywords}")
                    kg_start = time.time()
                    vrti_results, sparql_query_used = self._run_occupation_query(intent, top_k)
                    agent_results['kg_retrieval'] = {
                        'success': len(vrti_results) > 0,
                        'time': f"{time.time() - kg_start:.3f}s",
                        'results_count': len(vrti_results),
                        'method': 'wikidata-qid-crossref'
                    }
                    print(f"  → {len(vrti_results)} result(s) via Wikidata QID → VRTI")

                else:
                    # Dynamic SPARQL path (complex queries: era, year-range, place, gender…)
                    print("[Agent 2] SPARQLGenerationAgent ▸ generating SPARQL…")
                    sparql_ar = self.sparql_agent.generate(question, intent, top_k * 2)
                    query_data = sparql_ar.data
                    sparql_query_used = query_data['query']
                    agent_results['sparql_generation'] = {
                        'success': sparql_ar.success,
                        'time': f"{sparql_ar.execution_time:.3f}s",
                        'explanation': query_data.get('explanation', '')
                    }
                    print(f"  → {query_data.get('explanation', 'query generated')}")

                    print("[Agent 3] KGRetrievalAgent ▸ executing SPARQL…")
                    kg_start = time.time()
                    raw = self.vrti_retriever.execute_sparql(sparql_query_used, use_cache=True)
                    agent_results['kg_retrieval'] = {
                        'success': len(raw) > 0,
                        'time': f"{time.time() - kg_start:.3f}s",
                        'results_count': len(raw)
                    }
                    print(f"  → {len(raw)} result(s) from VRTI-KG")

                    if raw:
                        vrti_results = self.vrti_retriever.format_as_retrieval_result(
                            raw, query=question, base_score=0.98
                        )

                    # Fallback: if dynamic SPARQL returned nothing, try targeted methods
                    if not vrti_results:
                        vrti_results, sparql_query_used = self._run_fallback_search(
                            intent, top_k
                        )

        # ── Agent 4: Wikipedia Retrieval ──────────────────────
        wikipedia_chunks: List[RetrievalResult] = []
        if use_wikipedia:
            print("[Agent 4] WikipediaRetrievalAgent ▸ hybrid search…")
            w_start = time.time()

            # For person-specific queries, search by entity name (not the full question).
            # "Who was Michael Collins?" → "Michael Collins Ireland"
            # This surfaces the main article instead of disambiguation pages / actors.
            wiki_query = question
            if (intent.entity_names
                    and intent.query_type not in ("place", "temporal")
                    and not intent.year_range and not intent.location):
                wiki_query = f"{intent.entity_names[0]} Ireland"
                print(f"  [Agent 4] person query → wiki_query='{wiki_query}'")

            # Fetch extra results so we can filter down to top_k relevant ones
            wikipedia_chunks = self.retriever.hybrid_search(
                query=wiki_query,
                top_k=top_k * 3,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight
            )

            # Filter out clearly irrelevant or wrong-disambiguation articles
            if intent.entity_names:
                wikipedia_chunks = self._filter_wikipedia_results(
                    wikipedia_chunks, intent, top_k
                )
            else:
                wikipedia_chunks = wikipedia_chunks[:top_k]

            # Cap Wikipedia scores below VRTI to preserve source priority
            for chunk in wikipedia_chunks:
                chunk.combined_score = min(chunk.combined_score, 0.85)
                chunk.semantic_score = min(chunk.semantic_score, 0.85)
                chunk.keyword_score  = min(chunk.keyword_score,  0.85)

            agent_results['wikipedia_retrieval'] = {
                'success': len(wikipedia_chunks) > 0,
                'time': f"{time.time() - w_start:.3f}s",
                'results_count': len(wikipedia_chunks)
            }
            print(f"  → {len(wikipedia_chunks)} Wikipedia chunks")

        # ── Relevance gate ────────────────────────────────────────────────────────
        # For event/general queries WITH no specific named person, VRTI entries
        # whose score is below 0.70 add noise — drop only those low-scorers.
        # We NO LONGER drop ALL VRTI results for event queries, because VRTI has
        # authoritative biographical data for key figures named in events.
        if vrti_results and intent.query_type in ('general',) and not intent.entity_names:
            before = len(vrti_results)
            vrti_results = [r for r in vrti_results if r.combined_score >= 0.70]
            print(f"[Orchestrator] Event query: kept {len(vrti_results)}/{before} VRTI results (score≥0.70)")
        elif vrti_results and intent.entity_names:
            # Strict relevance filter: title must match (source_title contains person name)
            # This prevents wrong "Collins" entries from polluting the context.
            # Also handles Irish name variants: "O'Connell" ↔ "OConnell" ↔ "O Connell"
            def _normalise(s: str) -> str:
                """Normalise name for fuzzy comparison — strip apostrophes and extra spaces."""
                return re.sub(r"['’ʼ]", '', s).lower().strip()

            relevant = []
            for r in vrti_results:
                title_lower  = r.source_title.lower()
                text_lower   = r.text.lower()
                title_norm   = _normalise(r.source_title)
                text_norm    = _normalise(r.text)
                matched = False
                for name in intent.entity_names:
                    name_lower = name.lower()
                    name_norm  = _normalise(name)
                    parts      = name_lower.split()
                    parts_norm = name_norm.split()

                    # 1. Exact or substring match in title (most reliable)
                    if name_lower in title_lower or name_norm in title_norm:
                        matched = True; break

                    # 2. All name parts present in text (OR normalised variants)
                    if len(parts) > 1:
                        if all(p in text_lower for p in parts):
                            matched = True; break
                        if all(p in text_norm for p in parts_norm):
                            matched = True; break

                    # 3. Surname-only check (single token queries or fallback)
                    surname = parts[-1] if parts else name_lower
                    surname_norm = parts_norm[-1] if parts_norm else name_norm
                    if (surname in title_lower or surname_norm in title_norm
                            or surname in text_lower[:200]):
                        matched = True; break

                if matched:
                    relevant.append(r)

            if relevant:
                vrti_results = relevant
                print(f"[Orchestrator] Relevance gate: kept {len(relevant)} of original results")
            # else: keep all — VRTI may use a different name format than the query

        # ── Merge & Deduplicate ───────────────────────────────────────────────────
        if vrti_results:
            # Compute VRTI richness to decide how many Wikipedia slots to allocate.
            # Rich VRTI entry (has DIB link + dates + portrait) → Wikipedia gets 1 slot max.
            # Sparse VRTI entry → Wikipedia gets more slots to fill the gap.
            def _vrti_richness(results: List[RetrievalResult]) -> float:
                if not results:
                    return 0.0
                r = results[0]
                score = 0.0
                t = r.text.lower()
                if r.source_url:                             score += 0.25  # has DIB/Wikidata link
                if 'lived:' in t or 'born:' in t:           score += 0.25  # has dates
                if r.portrait_url:                           score += 0.20  # has portrait
                if 'occupation' in t or 'positions' in t:   score += 0.15  # Wikidata enriched
                if 'place of birth' in t:                   score += 0.15  # has place data
                return score

            richness = _vrti_richness(vrti_results)
            is_named_person_query = bool(intent.entity_names) and not intent.year_range

            if is_named_person_query and richness >= 0.75:
                # Complete VRTI entry — Wikipedia adds very little; give it 1 slot
                vrti_slots = min(len(vrti_results), top_k)
                wiki_slots = 1
                print(f"[Orchestrator] Rich VRTI entry (richness={richness:.2f}) → wiki_slots=1")
            elif is_named_person_query and richness >= 0.40:
                # Partial VRTI entry — Wikipedia fills narrative gaps
                vrti_slots = min(len(vrti_results), max(1, int(top_k * 0.75)))
                wiki_slots = max(1, top_k - vrti_slots)
            elif vrti_results and not is_named_person_query:
                # Era/temporal/place query — VRTI biographical context + Wikipedia narrative
                vrti_slots = min(len(vrti_results), max(1, int(top_k * 0.70)))
                wiki_slots = max(1, top_k - vrti_slots)
            else:
                # Sparse VRTI — Wikipedia primary
                vrti_slots = min(len(vrti_results), max(1, int(top_k * 0.50)))
                wiki_slots = max(1, top_k - vrti_slots)

            merged = vrti_results[:vrti_slots] + wikipedia_chunks[:wiki_slots]
        else:
            merged = wikipedia_chunks

        seen: Dict[str, RetrievalResult] = {}
        for r in merged:
            key = r.source_title.lower().strip()
            if key not in seen or r.combined_score > seen[key].combined_score:
                seen[key] = r
        final_chunks = sorted(seen.values(), key=lambda r: r.combined_score, reverse=True)

        contexts = [
            {
                'text': r.text,
                'source_title': r.source_title,
                'source_url': r.source_url,
                'combined_score': r.combined_score,
                'semantic_score': r.semantic_score,
                'keyword_score':  r.keyword_score,
                'community_id': r.community_id,
                'source_type': getattr(r, 'source_type', 'wikipedia'),
                'vrti_uri':     getattr(r, 'vrti_uri', ''),
                'portrait_url': getattr(r, 'portrait_url', ''),
                'birth_wkt':    getattr(r, 'birth_wkt', ''),
                'death_wkt':    getattr(r, 'death_wkt', ''),
                'place_wkt':    getattr(r, 'place_wkt', ''),
                'person_name':  getattr(r, 'person_name', ''),
            }
            for r in final_chunks
        ]

        # Community context (optional)
        community_summaries = []
        if use_community_context:
            communities = {r.community_id for r in final_chunks if r.community_id >= 0}
            for comm_id in list(communities)[:2]:
                cc = self.retriever.get_community_context(comm_id)
                if cc:
                    community_summaries.append({
                        'community_id': comm_id,
                        'top_entities': [e['entity'] for e in cc.get('top_entities', [])[:5]],
                        'sources': cc.get('sources', [])[:3]
                    })

        # ── Agent 5: Synthesis ────────────────────────────────
        print("[Agent 5] SynthesisAgent ▸ generating answer…")
        syn_ar = self.synthesis_agent.synthesize(question, contexts, intent)
        llm_result = syn_ar.data
        agent_results['synthesis'] = {
            'success': syn_ar.success,
            'time': f"{syn_ar.execution_time:.3f}s"
        }
        print(f"  → answer: {len(llm_result.get('answer',''))} chars")

        total_time = time.time() - overall_start
        print(f"[Orchestrator] ─── done in {total_time:.2f}s ───\n")

        return {
            'question': question,
            'answer': llm_result['answer'],
            'citations': llm_result['citations'],
            'num_contexts_used': llm_result['num_contexts_used'],
            'communities': community_summaries,
            'cached': False,
            'response_time': total_time,
            'retrieval_time': sum(
                float(v.get('time', '0s').rstrip('s'))
                for k, v in agent_results.items()
                if k in ('kg_retrieval', 'wikipedia_retrieval', 'reverse_search', 'place_query')
                and isinstance(v, dict) and 'time' in v
            ),
            'generation_time': float(agent_results.get('synthesis', {}).get('time', '0s').rstrip('s')),
            'vrti_used': len(vrti_results) > 0,
            'vrti_results_count': sum(1 for c in contexts if c.get('source_type', '').startswith('vrti')),
            'sparql_query': sparql_query_used,
            'retrieved_contexts': contexts,
            'agent_results': agent_results,
            'query_intent': {
                'type': intent.query_type,
                'year_range': list(intent.year_range) if intent.year_range else None,
                'occupation_keywords': intent.occupation_keywords,
                'entity_names': intent.entity_names,
                'era_keywords': intent.era_keywords,
                'location': intent.location,
                'place_query_type': intent.place_query_type,
                'gender_filter': intent.gender_filter,
            }
        }

    # ── private helpers ───────────────────────────────────────

    def _filter_wikipedia_results(
        self,
        chunks: List[RetrievalResult],
        intent: 'QueryIntent',
        top_k: int
    ) -> List[RetrievalResult]:
        """
        Remove Wikipedia articles that are clearly about the wrong entity.

        Rules applied (in order):
        1. Keep articles whose title contains at least one queried entity name.
        2. Among those, prefer articles whose title is NOT a known-disambiguation
           marker for a different profession/context (e.g. "Michael Collins (Irish actor)"
           when looking for the revolutionary is dropped; "Michael Collins" is kept).
        3. Fall back to the top-k unfiltered results if nothing passes rule 1.
        """
        # Markers that indicate a disambiguation — if the article title contains one
        # of these AND a different profession/context than what we expect, skip it.
        # Match without requiring opening parenthesis so
        # "(Irish actor)" is caught by "actor)" etc.
        DISCARD_DISAMBIG = [
            "actor)", "actress)", "musician)", "singer)", "footballer)",
            "rugby)", "boxer)", "cricketer)", "athlete)", "judge)",
            "lawyer)", "trainer)", "coach)", "(surname)", "(given name)",
            "(disambiguation)", "killing of", "murder of", "death of",
        ]

        name_lower_list = [n.lower() for n in intent.entity_names]

        # Step 1 — keep only chunks whose title contains an entity name
        name_matched = []
        for r in chunks:
            title = r.source_title.lower()
            if any(n in title for n in name_lower_list):
                name_matched.append(r)

        if not name_matched:
            # Nothing matched by name — return original top_k (better than nothing)
            return chunks[:top_k]

        # Step 2 — prefer titles WITHOUT disambiguation markers
        clean = [r for r in name_matched
                 if not any(d in r.source_title.lower() for d in DISCARD_DISAMBIG)]

        chosen = clean if clean else name_matched
        return chosen[:top_k]

    def _run_named_person_query(
        self, intent: QueryIntent, top_k: int
    ) -> Tuple[List[RetrievalResult], str]:
        """
        Direct name-based VRTI lookup for specific person queries like "Who was Michael Collins?"

        Strategy:
        1. Try full name (e.g., "michael collins") — most precise
        2. Try first + last word separately via VRTI name query
        3. Try surname only as final fallback
        Returns only results whose title matches the queried name (no accidental same-surname results).
        """
        for name in intent.entity_names[:2]:
            name_stripped = name.strip()

            # Attempt 1: full name CONTAINS search
            raw = self.vrti_retriever.query_person_by_name(name_stripped, limit=top_k * 3)
            if raw:
                # Score by name similarity — exact full-name match ranks highest
                name_lower = name_stripped.lower()

                def _name_score(row: Dict) -> float:
                    full = row.get('fullName', '').lower()
                    if full == name_lower:
                        return 1.0
                    if name_lower in full:
                        return 0.9
                    parts = name_lower.split()
                    if len(parts) > 1 and all(p in full for p in parts):
                        return 0.85
                    return 0.5

                raw_scored = sorted(raw, key=_name_score, reverse=True)
                # Keep only high-quality name matches (score >= 0.85), else keep top-k
                top_matches = [r for r in raw_scored if _name_score(r) >= 0.85]
                if top_matches:
                    raw_scored = top_matches

                results = self.vrti_retriever.format_as_retrieval_result(
                    raw_scored[:top_k], query=intent.original_query, base_score=0.99
                )
                print(f"  [DirectNameSearch] '{name_stripped}' → {len(raw_scored)} raw, "
                      f"kept {len(results)} after scoring")
                return results, self.vrti_retriever.last_query

            # Attempt 2: surname only
            if ' ' in name_stripped:
                surname = name_stripped.split()[-1]
                raw = self.vrti_retriever.query_person_by_name(surname, limit=top_k * 2)
                if raw:
                    # Filter to only those whose name contains the first name too
                    firstname = name_stripped.split()[0].lower()
                    exact = [r for r in raw
                             if firstname in r.get('fullName', '').lower()]
                    chosen = exact if exact else raw[:top_k]
                    results = self.vrti_retriever.format_as_retrieval_result(
                        chosen[:top_k], query=intent.original_query, base_score=0.97
                    )
                    print(f"  [DirectNameSearch] surname '{surname}' → {len(chosen)} result(s)")
                    return results, self.vrti_retriever.last_query

        # Attempt 3: Wikidata-direct fallback — keeps biographical facts and
        # portraits working while the VRTI endpoint is down (HTTP 503) or has
        # no entry for this person.
        for name in intent.entity_names[:2]:
            results = self.vrti_retriever.wikidata_person_fallback(
                name.strip(), intent.original_query
            )
            if results:
                print(f"  [DirectNameSearch] Wikidata fallback → {results[0].source_title}")
                return results, None

        return [], None

    def _run_occupation_query(
        self, intent: QueryIntent, top_k: int
    ) -> Tuple[List[RetrievalResult], str]:
        """Occupation-first VRTI query via Wikidata QID cross-reference.

        Flow:
        1. For each occupation keyword, ask Wikidata for Irish people with that occupation
        2. Collect all Wikidata QIDs returned
        3. Query VRTI for persons with owl:sameAs in that QID set
        4. Apply era/century/year-range filter if present
        5. Fall back to era-based search if Wikidata returns nothing
        """
        all_qids: List[str] = []
        for occ in intent.occupation_keywords[:3]:
            qids = self.reverse_search.find_irish_people_by_occupation(occ, limit=80)
            all_qids.extend(qids)
            if len(all_qids) >= 60:
                break

        # Deduplicate
        all_qids = list(dict.fromkeys(all_qids))

        if all_qids:
            print(f"[OccupationQIDSearch] {len(all_qids)} Wikidata QIDs → querying VRTI")
            raw = self.vrti_retriever.query_people_by_wikidata_qids(all_qids, limit=top_k * 2)

            # Apply era/year filter in Python if intent has one
            if raw and intent.year_range:
                s, e = intent.year_range
                from vrti_schema import years_to_centuries
                cents = set(years_to_centuries(s, e))
                def _in_range(row: Dict) -> bool:
                    c_uri = row.get('century', '')
                    if c_uri:
                        try:
                            c_num = int(c_uri.split('/c')[-1])
                            return c_num in cents
                        except Exception:
                            pass
                    return True   # keep if no century data
                raw = [r for r in raw if _in_range(r)] or raw  # keep all if filter empties

            if raw:
                # Apply gender filter if needed
                if intent.gender_filter:
                    raw = self._filter_by_gender(raw, intent.gender_filter)
                results = self.vrti_retriever.format_as_retrieval_result(
                    raw[:top_k], query=intent.original_query, base_score=0.97
                )
                return results, self.vrti_retriever.last_query

        # No occupation-matched people found in VRTI. This happens when Wikidata
        # is rate-limited (429 on the shared Space IP) OR when DIB entries simply
        # aren't linked to this occupation on Wikidata (e.g. teachers).
        # CRITICAL: do NOT fall back to a generic era search here — that returns
        # people who are NOT in the requested occupation (a judge/singer for
        # "teachers"), which reads as a hallucination. Return empty so the
        # synthesis honestly says it couldn't find them in VRTI and suggests
        # enabling Wikipedia.
        print(f"[OccupationQIDSearch] No VRTI matches for {intent.occupation_keywords} "
              f"— returning empty (era fallback would return non-matching people)")
        return [], getattr(self.vrti_retriever, 'last_query', '')

    def _run_lived_in_query(
        self, intent: QueryIntent, top_k: int
    ) -> Tuple[List[RetrievalResult], str]:
        """Route to VRTI lived_in (born OR died) query with place alias expansion."""
        loc = intent.location or ''
        keywords = expand_place_name(loc)
        print(f"[Agent 3] Lived-in query: '{loc}' → aliases={keywords}")
        raw = self.vrti_retriever.query_people_lived_in(keywords, limit=top_k * 3)
        if not raw:
            return [], self.vrti_retriever.last_query
        # Apply gender filter in Python if needed
        if intent.gender_filter:
            raw = self._filter_by_gender(raw, intent.gender_filter)
        results = self.vrti_retriever.format_as_retrieval_result(
            raw, query=intent.original_query, base_score=0.98
        )
        return results, self.vrti_retriever.last_query

    def _run_gender_query(
        self, intent: QueryIntent, top_k: int
    ) -> Tuple[List[RetrievalResult], str]:
        """Pure gender query — retrieve people by gender, optionally filtered by century."""
        gender = intent.gender_filter or 'female'
        century = None
        if intent.year_range:
            cents = years_to_centuries(*intent.year_range)
            century = cents[0] if len(cents) == 1 else None  # single century only
        print(f"[Agent 3] Gender query: '{gender}', century={century}")
        raw = self.vrti_retriever.query_people_by_gender(gender, century=century, limit=top_k * 2)
        if not raw:
            return [], self.vrti_retriever.last_query
        return (
            self.vrti_retriever.format_as_retrieval_result(raw, query=intent.original_query, base_score=0.97),
            self.vrti_retriever.last_query
        )

    def _run_reverse_query(self, intent: QueryIntent, top_k: int) -> Tuple[List[RetrievalResult], str]:
        """Try VRTI first (authoritative for Irish people), then fall back to Wikidata."""
        if not intent.location:
            return [], None
        loc = intent.location
        keywords = expand_place_name(loc)
        print(f"[Agent 3] {intent.query_type}: '{loc}' → aliases={keywords}")

        # Try VRTI first
        if intent.query_type == 'reverse_death':
            raw = self.vrti_retriever.query_people_died_in(keywords, limit=top_k * 2)
        else:
            raw = self.vrti_retriever.query_people_born_in(keywords, limit=top_k * 2)

        if raw:
            print(f"  → VRTI: {len(raw)} results")
            # Apply gender filter in Python if needed
            if intent.gender_filter:
                raw = self._filter_by_gender(raw, intent.gender_filter)
            return (
                self.vrti_retriever.format_as_retrieval_result(raw, query=intent.original_query, base_score=0.98),
                self.vrti_retriever.last_query
            )

        # Wikidata fallback
        print(f"  → VRTI empty, trying Wikidata for '{loc}'")
        if intent.query_type == 'reverse_death':
            people = self.reverse_search.find_people_by_place_of_death(loc, limit=10)
        else:
            people = self.reverse_search.find_people_by_place_of_birth(loc, limit=10)
        if not people:
            return [], f"Wikidata reverse: {intent.query_type}={loc}"
        irish = self.reverse_search.cross_reference_with_vrti(people, self.vrti_retriever)
        final = irish if irish else people
        results = self._fmt_reverse(final, intent.query_type)
        return results, f"Wikidata reverse: {intent.query_type}={loc}"

    @staticmethod
    def _filter_by_gender(raw: List[Dict], gender: str) -> List[Dict]:
        """Filter VRTI raw results by gender URI string."""
        gender_lower = gender.lower()
        # Gender URI ends in "#Male" or "#Female"
        return [
            r for r in raw
            if r.get('gender', '').lower().endswith(f'#{gender_lower}')
               or r.get('gender', '').lower().endswith(f'/{gender_lower}')
        ] or raw  # if no gender data at all, return unfiltered

    def _run_place_query(self, intent: QueryIntent, top_k: int) -> Tuple[List[RetrievalResult], str]:
        place = intent.entity_names[0] if intent.entity_names else _derive_place_name(intent.original_query)
        if not place:
            return [], getattr(self.vrti_retriever, 'last_query', '')
        print(f"[Agent 3] Place query: '{place}'")
        raw = self.vrti_retriever.query_place_by_name(place, limit=top_k)
        if not raw:
            return [], self.vrti_retriever.last_query
        return self.vrti_retriever.format_place_results(raw, query=place, base_score=0.98), \
               self.vrti_retriever.last_query

    def _run_fallback_search(
        self, intent: QueryIntent, top_k: int
    ) -> Tuple[List[RetrievalResult], str]:
        """
        Fallback when dynamic SPARQL returns nothing.
        Uses the comprehensive methods on VRTIKGRetriever (no templates, full fields).
        """
        # 0. Location fallback (lived_in / born_in / died_in with dynamic SPARQL failure)
        if intent.location:
            keywords = expand_place_name(intent.location)
            pqt = intent.place_query_type or 'lived_in'
            print(f"[Fallback] {pqt} search: '{intent.location}'")
            if pqt == 'born_in':
                raw = self.vrti_retriever.query_people_born_in(keywords, limit=top_k * 2)
            elif pqt == 'died_in':
                raw = self.vrti_retriever.query_people_died_in(keywords, limit=top_k * 2)
            else:
                raw = self.vrti_retriever.query_people_lived_in(keywords, limit=top_k * 2)
            if raw:
                if intent.gender_filter:
                    raw = self._filter_by_gender(raw, intent.gender_filter)
                return (
                    self.vrti_retriever.format_as_retrieval_result(raw, query=intent.original_query, base_score=0.96),
                    self.vrti_retriever.last_query
                )

        # 1. Gender + year-range fallback
        if intent.gender_filter and intent.year_range:
            s, e = intent.year_range
            cents = years_to_centuries(s, e)
            century = cents[0] if len(cents) == 1 else None
            print(f"[Fallback] gender={intent.gender_filter} century={century}")
            raw = self.vrti_retriever.query_people_by_gender(intent.gender_filter, century=century, limit=top_k * 2)
            if raw:
                return (
                    self.vrti_retriever.format_as_retrieval_result(raw, query=intent.original_query, base_score=0.96),
                    self.vrti_retriever.last_query
                )

        # 2. Year-range fallback
        if intent.year_range:
            s, e = intent.year_range
            print(f"[Fallback] year-range search {s}–{e}")
            raw = self.vrti_retriever.query_people_by_year_range(s, e, limit=top_k * 2)
            if raw:
                if intent.gender_filter:
                    raw = self._filter_by_gender(raw, intent.gender_filter)
                return (
                    self.vrti_retriever.format_as_retrieval_result(raw, query=intent.original_query, base_score=0.96),
                    self.vrti_retriever.last_query
                )

        # 3. Era keyword fallback
        if intent.era_keywords:
            for era_kw in intent.era_keywords[:2]:
                # Map to actual VRTI era substrings
                kw = era_kw.lower()
                if '19' in kw or 'victorian' in kw:
                    kw = 'modern'
                elif '18' in kw or 'georgian' in kw:
                    kw = 'modern'
                elif '17' in kw:
                    kw = 'early-modern'
                elif 'mediev' in kw:
                    kw = 'medieval'
                print(f"[Fallback] era search: '{kw}'")
                raw = self.vrti_retriever.query_people_by_era(kw, limit=top_k * 2)
                if raw:
                    if intent.gender_filter:
                        raw = self._filter_by_gender(raw, intent.gender_filter)
                    return (
                        self.vrti_retriever.format_as_retrieval_result(raw, query=intent.original_query, base_score=0.96),
                        self.vrti_retriever.last_query
                    )

        # 4. Name search (try original, reversed, surname)
        for name in intent.entity_names[:2]:
            candidates = [name]
            if ' ' in name:
                parts = name.split()
                candidates.append(f"{parts[-1]}, {' '.join(parts[:-1])}")  # "Collins, Michael"
                candidates.append(parts[-1])                                 # "Collins"
            for search_name in candidates:
                print(f"[Fallback] name search: '{search_name}'")
                raw = self.vrti_retriever.query_person_by_name(search_name, top_k)
                if raw:
                    return (
                        self.vrti_retriever.format_as_retrieval_result(raw, query=name, base_score=0.97),
                        self.vrti_retriever.last_query
                    )

        # 5. Occupation-only fallback — VRTI has no occupation field.
        # When an occupation query returns nothing above, pull a broad set of
        # notable persons from the Modern era and let the synthesis LLM select
        # those relevant to the requested occupation.
        if intent.occupation_keywords and not intent.year_range and not intent.entity_names:
            print(f"[Fallback] Occupation-only query → broad Modern era search")
            # Try "modern" first (1750–1922), then "post-1922", then all
            for era_kw in ('modern', 'post-1922', 'medieval'):
                raw = self.vrti_retriever.query_people_by_era(era_kw, limit=top_k * 3)
                if raw:
                    if intent.gender_filter:
                        raw = self._filter_by_gender(raw, intent.gender_filter)
                    print(f"  → Occupation fallback: {len(raw)} from era '{era_kw}'")
                    return (
                        self.vrti_retriever.format_as_retrieval_result(
                            raw[:top_k * 2],
                            query=intent.original_query,
                            base_score=0.90,  # Slightly lower — occupation match is approximate
                        ),
                        self.vrti_retriever.last_query
                    )

        return [], None

    def _fmt_reverse(self, people: List[Dict], rtype: str, base: float = 0.95) -> List[RetrievalResult]:
        out = []
        for i, p in enumerate(people):
            name = p.get('name', 'Unknown')
            parts = [name]
            if p.get('description'):  parts.append(f"Description: {p['description']}")
            if p.get('birth_date'):   parts.append(f"Born: {p['birth_date'][:10]}")
            if p.get('death_date'):   parts.append(f"Died: {p['death_date'][:10]}")
            if rtype == 'reverse_birth' and p.get('place_of_birth'):
                parts.append(f"Place of birth: {p['place_of_birth']}")
            if rtype == 'reverse_death' and p.get('place_of_death'):
                parts.append(f"Place of death: {p['place_of_death']}")
            if p.get('in_vrti') and p.get('dib_uri'):
                parts.append(f"Full biography: {p['dib_uri']}")
            text = ". ".join(parts) + "."
            in_vrti = p.get('in_vrti', False)
            out.append(RetrievalResult(
                chunk_id=f"rev_{p.get('wikidata_id', str(i))}",
                text=text,
                source_title=f"{'Dictionary of Irish Biography' if in_vrti else 'Wikidata'} - {name}",
                source_url=p.get('dib_uri') or p.get('wikidata_uri', ''),
                semantic_score=base - i * 0.01,
                keyword_score=base - i * 0.01,
                combined_score=base - i * 0.01,
                community_id=-1,
                rank=i + 1,
                source_type="vrti-kg" if in_vrti else "wikidata"
            ))
        return out


__all__ = [
    'QueryIntent', 'AgentResult',
    'QueryAnalysisAgent', 'SPARQLGenerationAgent', 'SynthesisAgent',
    'GraphRAGOrchestrator'
]
