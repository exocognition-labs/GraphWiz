"""
VRTI-KG Schema Definitions and Constants
Virtual Treasury of Ireland Knowledge Graph configuration and data structures

All values here are verified against the live VRTI endpoint.
"""

from dataclasses import dataclass
from typing import Optional


# VRTI-KG Configuration
VRTI_CONFIG = {
    'endpoint': 'https://virtuoso.virtualtreasury.ie/sparql/',
    'graph_uri': 'https://kg.virtualtreasury.ie/graph/DIB-v1',
    # 6s, no retry: this is an interactive app, and a SPARQL query that takes
    # longer than this is unusable. The old 20s × 2 retries × up to 4 search
    # strategies could stack to ~160s when the Virtuoso endpoint was slow —
    # the root cause of the "loads forever" hang. A timeout now trips the
    # circuit breaker immediately so the rest of the query (and follow-ups)
    # fall back to local Wikipedia + Wikidata instantly.
    'timeout': 6,
    'retry_attempts': 1,
    'cache_ttl': 3600  # 1 hour
}

# Namespace Prefixes for SPARQL queries
VRTI_PREFIXES = {
    'crm':      'http://erlangen-crm.org/current/',
    'vrti':     'https://www.w3id.org/virtual-treasury/ontology#',
    'rdfs':     'http://www.w3.org/2000/01/rdf-schema#',
    'owl':      'http://www.w3.org/2002/07/owl#',
    'xsd':      'http://www.w3.org/2001/XMLSchema#',
    'dct':      'http://purl.org/dc/terms/',
    'vrtivocab':'https://www.w3id.org/virtual-treasury/vocabulary#'
}

# ── ACTUAL VRTI_ERA values (verified from live endpoint) ─────────────────────
# These are the ONLY 4 era URIs in the graph.  Old code used "19th-Century" etc.
VRTI_ERAS_ACTUAL = [
    "https://www.w3id.org/virtual-treasury/vocabulary#Medieval-400-1499",
    "https://www.w3id.org/virtual-treasury/vocabulary#Early-Modern-1500-1749",
    "https://www.w3id.org/virtual-treasury/vocabulary#Modern-1750-1922",
    "https://www.w3id.org/virtual-treasury/vocabulary#Modern-Post-1922",
]

# Human-readable labels used in prompts / display
VRTI_ERA_LABELS = {
    "Medieval-400-1499":     "Medieval (400–1499)",
    "Early-Modern-1500-1749": "Early Modern (1500–1749)",
    "Modern-1750-1922":      "Modern (1750–1922)",
    "Modern-Post-1922":      "Modern Post-1922",
}

# ── Century URIs (verified from live endpoint) ────────────────────────────────
# vrti:century property on E21_Person points to these URIs.
# These ARE indexed and fast.  Prefer these over SUBSTR-based year filters.
CENTURY_URI_BASE = "https://kg.virtualtreasury.ie/century/"

CENTURY_COUNTS = {   # approximate counts from live endpoint
    1: 1, 2: 1, 5: 27, 6: 78, 7: 104, 8: 63, 9: 57,
    10: 35, 11: 52, 12: 86, 13: 150, 14: 206, 15: 184,
    16: 305, 17: 823, 18: 1030, 19: 2518, 20: 4224, 21: 680
}

PLACES_COUNT = 66_771  # present-day-places-v1 graph, verified from live endpoint

def century_uri(n: int) -> str:
    """Return the VRTI century URI for century n (e.g. 19 → .../c19)."""
    return f"{CENTURY_URI_BASE}c{n}"

def years_to_centuries(start: int, end: int) -> list:
    """
    Map a year range to a list of century numbers.
    E.g. 1800–1900 → [19],  1750–1900 → [18, 19],  1600–1750 → [17, 18]
    """
    start_c = (start - 1) // 100 + 1
    end_c   = (end   - 1) // 100 + 1
    return list(range(start_c, end_c + 1))

def year_to_era_label(year: int) -> str:
    """Map a year to the VRTI_ERA label suffix for CONTAINS matching."""
    if year < 1500:  return "Medieval"
    if year < 1750:  return "Early-Modern"
    if year < 1923:  return "Modern"
    return "Post-1922"

# ── Gender URIs (verified from live endpoint) ─────────────────────────────────
GENDER_URI = {
    'male':   'https://www.w3id.org/virtual-treasury/ontology#Male',
    'female': 'https://www.w3id.org/virtual-treasury/ontology#Female',
}

# ── Graphs ────────────────────────────────────────────────────────────────────
DIB_GRAPH    = "https://kg.virtualtreasury.ie/graph/DIB-v1"
PLACES_GRAPH = "https://kg.virtualtreasury.ie/graph/present-day-places-v1"

# ── Historical place-name aliases ─────────────────────────────────────────────
# When a user asks about a place, expand to known alternative names for broader search.
# "Mount Argus" isn't in the KG as a townland – fall back to broader Dublin search.
HISTORICAL_PLACE_ALIASES: dict = {
    # Historical name mappings
    "mount argus":   ["mount argus", "harold", "dublin"],
    "dún laoghaire": ["dún laoghaire", "dun laoghaire", "kingstown"],
    "cobh":          ["cobh", "cove", "queenstown"],
    "offaly":        ["offaly", "king's county", "kings county"],
    "laois":         ["laois", "leix", "queen's county", "queens county"],
    "tullamore":     ["tullamore", "charleville"],
    "derry":         ["derry", "londonderry"],
    "kingstown":     ["kingstown", "dun laoghaire", "dún laoghaire"],
    "queenstown":    ["queenstown", "cobh"],
    "kildare":       ["kildare", "county kildare"],
    "wicklow":       ["wicklow", "county wicklow"],
    "waterford":     ["waterford", "port láirge"],
    "galway":        ["galway", "gaillimh"],
    "limerick":      ["limerick", "luimneach"],
    "kilkenny":      ["kilkenny", "cill chainnigh"],
    # Province expansions — try constituent counties in order
    "munster":       ["cork", "kerry", "limerick", "tipperary", "clare", "waterford"],
    "leinster":      ["dublin", "wicklow", "wexford", "kildare", "meath", "kilkenny", "carlow", "laois", "westmeath", "offaly", "longford", "louth"],
    "connacht":      ["galway", "mayo", "sligo", "roscommon", "leitrim"],
    "ulster":        ["antrim", "armagh", "down", "fermanagh", "derry", "tyrone", "donegal", "monaghan", "cavan"],
    "connaught":     ["galway", "mayo", "sligo", "roscommon", "leitrim"],  # alt spelling
}

def expand_place_name(place: str) -> list:
    """
    Return a list of search terms for a place name, including historical aliases.
    Always includes the original name.
    """
    key = place.lower().strip()
    aliases = HISTORICAL_PLACE_ALIASES.get(key, [key])
    # ensure original is always first
    if key not in aliases:
        aliases = [key] + aliases
    return aliases


@dataclass
class VRTIPerson:
    """Structured representation of a VRTI-KG person entity with all attributes."""
    person_uri:    str
    full_name:     str
    era:           Optional[str] = None
    century:       Optional[str] = None   # URI like .../century/c19
    wikidata_uri:  Optional[str] = None
    dib_uri:       Optional[str] = None
    gender:        Optional[str] = None   # vrti:Male or vrti:Female
    floruit_lower: Optional[str] = None
    floruit_upper: Optional[str] = None
    birth_places:  Optional[str] = None
    death_places:  Optional[str] = None
    birth_year:       Optional[str] = None   # ISO date from crm:E67_Birth (P82b latest)
    death_year:       Optional[str] = None   # ISO date from crm:E69_Death (P82b latest)
    birth_year_early: Optional[str] = None   # P82a earliest possible birth date (uncertain)
    death_year_early: Optional[str] = None   # P82a earliest possible death date (uncertain)
    portrait_url:     Optional[str] = None   # Wikimedia Commons image URL (crm:P62i_is_depicted_by)
    forename:         Optional[str] = None   # vrti:Forename e.g. "Michael"
    surname:          Optional[str] = None   # vrti:Surname  e.g. "Collins"
    birth_county:     Optional[str] = None   # County via P89_falls_within (present-day places)
    birth_province:   Optional[str] = None   # Province via P89_falls_within chain
    death_county:     Optional[str] = None
    death_province:   Optional[str] = None
    birth_wkt:        Optional[str] = None   # GeoSPARQL WKT point for birth place map pin
    death_wkt:        Optional[str] = None   # GeoSPARQL WKT point for death place map pin

    def to_display_text(self) -> str:
        parts = [f"Name: {self.full_name}"]
        if self.era:
            era_key = self.era.split('#')[-1]
            parts.append(f"Era: {VRTI_ERA_LABELS.get(era_key, era_key)}")
        if self.wikidata_uri:
            wid = self.wikidata_uri.split('/')[-1]
            parts.append(f"Wikidata: {wid}")
        if self.dib_uri:
            parts.append(f"DIB: {self.dib_uri}")
        return " | ".join(parts)

    def __repr__(self) -> str:
        return f"VRTIPerson(name={self.full_name}, era={self.era})"


def build_prefix_string() -> str:
    lines = [f"PREFIX {p}: <{u}>" for p, u in VRTI_PREFIXES.items()]
    return "\n".join(lines)


__all__ = [
    'VRTI_CONFIG', 'VRTI_PREFIXES', 'VRTI_ERAS_ACTUAL', 'VRTI_ERA_LABELS',
    'CENTURY_URI_BASE', 'CENTURY_COUNTS', 'GENDER_URI',
    'DIB_GRAPH', 'PLACES_GRAPH', 'HISTORICAL_PLACE_ALIASES',
    'century_uri', 'years_to_centuries', 'year_to_era_label', 'expand_place_name',
    'VRTIPerson', 'build_prefix_string',
]
