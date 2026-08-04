"""
VRTI-KG SPARQL Retriever
========================
All query methods verified against the live VRTI endpoint.

Key schema facts (verified):
- vrti:century    → <https://kg.virtualtreasury.ie/century/cNN>  USE THIS for date ranges
- vrti:VRTI_ERA   → 4 values only: Medieval-400-1499, Early-Modern-1500-1749,
                    Modern-1750-1922, Modern-Post-1922
- crm:P2_has_type → vrti:Male / vrti:Female  (for gender)
- Birth/death place → crm:P7_took_place_at → present-day-places graph
- P74 (residence) → 0 usage — not in this KG
- 7,934 persons with birth place, 7,614 with death place (out of 10,624 total)
"""

import time
import math
import hashlib
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Tuple
from urllib.parse import quote, unquote


# ── Irish Grid → WGS84 ──────────────────────────────────────────────────────
# VRTI/Logainm store place geometry as an Irish Grid reference (a 100km-square
# letter + within-square easting/northing), NOT as lat/lon WKT. To map a place
# like we map a person's birth/death point, we convert it here. Verified
# against known references (Cork, Galway, Belfast) to within ~20m.
_IG_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # 'I' omitted


def _ig_square_offset(square: str):
    sq = (square or "").strip().upper()
    if len(sq) != 1 or sq not in _IG_LETTERS:
        return None
    idx = _IG_LETTERS.index(sq)
    return (idx % 5) * 100000, (4 - idx // 5) * 100000


def irish_grid_to_latlon(easting: float, northing: float):
    """Full Irish Grid easting/northing (metres) → (lat, lon) on WGS84."""
    a, b = 6377340.189, 6356034.447          # Airy Modified 1849
    F0 = 1.000035
    lat0, lon0 = math.radians(53.5), math.radians(-8.0)
    N0, E0 = 250000.0, 200000.0
    e2 = 1 - (b * b) / (a * a)
    n = (a - b) / (a + b)
    lat, M = lat0, 0.0
    for _ in range(100):
        lat = (northing - N0 - M) / (a * F0) + lat
        Ma = (1 + n + 1.25 * n * n + 1.25 * n ** 3) * (lat - lat0)
        Mb = (3 * n + 3 * n * n + 2.625 * n ** 3) * math.sin(lat - lat0) * math.cos(lat + lat0)
        Mc = (1.875 * n * n + 1.875 * n ** 3) * math.sin(2 * (lat - lat0)) * math.cos(2 * (lat + lat0))
        Md = (35.0 / 24.0) * n ** 3 * math.sin(3 * (lat - lat0)) * math.cos(3 * (lat + lat0))
        M = b * F0 * (Ma - Mb + Mc - Md)
        if abs(northing - N0 - M) < 1e-5:
            break
    sinlat = math.sin(lat)
    nu = a * F0 / math.sqrt(1 - e2 * sinlat * sinlat)
    rho = a * F0 * (1 - e2) / (1 - e2 * sinlat * sinlat) ** 1.5
    eta2 = nu / rho - 1
    t, sec = math.tan(lat), 1 / math.cos(lat)
    VII = t / (2 * rho * nu)
    VIII = t / (24 * rho * nu ** 3) * (5 + 3 * t ** 2 + eta2 - 9 * t ** 2 * eta2)
    IX = t / (720 * rho * nu ** 5) * (61 + 90 * t ** 2 + 45 * t ** 4)
    X = sec / nu
    XI = sec / (6 * nu ** 3) * (nu / rho + 2 * t ** 2)
    XII = sec / (120 * nu ** 5) * (5 + 28 * t ** 2 + 24 * t ** 4)
    XIIA = sec / (5040 * nu ** 7) * (61 + 662 * t ** 2 + 1320 * t ** 4 + 720 * t ** 6)
    dE = easting - E0
    lat_a = lat - VII * dE ** 2 + VIII * dE ** 4 - IX * dE ** 6
    lon_a = lon0 + X * dE - XI * dE ** 3 + XII * dE ** 5 - XIIA * dE ** 7
    # Airy geodetic → cartesian → Helmert (Ireland 1965 → WGS84) → WGS84 geodetic
    sp, cp, sl, cl = math.sin(lat_a), math.cos(lat_a), math.sin(lon_a), math.cos(lon_a)
    nuC = a / math.sqrt(1 - e2 * sp * sp)
    x, y, z = nuC * cp * cl, nuC * cp * sl, (1 - e2) * nuC * sp
    tx, ty, tz, s = -482.530, 130.596, -564.557, -8.150e-6
    rx, ry, rz = (math.radians(v / 3600) for v in (-1.042, -0.214, -0.631))
    x2 = tx + (1 + s) * (x - rz * y + ry * z)
    y2 = ty + (1 + s) * (rz * x + y - rx * z)
    z2 = tz + (1 + s) * (-ry * x + rx * y + z)
    aw, bw = 6378137.0, 6356752.314245       # GRS80 / WGS84
    e2w = 1 - (bw * bw) / (aw * aw)
    p = math.sqrt(x2 * x2 + y2 * y2)
    latw = math.atan2(z2, p * (1 - e2w))
    for _ in range(8):
        sw = math.sin(latw)
        nuw = aw / math.sqrt(1 - e2w * sw * sw)
        latw = math.atan2(z2 + e2w * nuw * sw, p)
    return math.degrees(latw), math.degrees(math.atan2(y2, x2))


def irish_grid_point_wkt(square: str, easting, northing) -> str:
    """Build a 'POINT(lon lat)' WKT from a Logainm square + within-square E/N."""
    off = _ig_square_offset(square)
    if off is None:
        return ''
    try:
        full_e = off[0] + float(easting)
        full_n = off[1] + float(northing)
        lat, lon = irish_grid_to_latlon(full_e, full_n)
    except Exception:
        return ''
    if not (51.0 <= lat <= 56.0 and -11.0 <= lon <= -5.0):
        return ''   # outside Ireland → reject bad data
    return f"POINT({lon:.6f} {lat:.6f})"


def normalise_commons_url(url: str) -> str:
    """Turn any Wikimedia Commons reference into a directly-embeddable,
    percent-encoded Special:FilePath URL.

    Irish portrait filenames routinely contain apostrophes, spaces and
    parentheses (e.g. Daniel O'Connell) — without encoding, these URLs
    break downstream rendering and the image silently never appears.
    """
    if not url or not url.startswith('http'):
        return url or ''
    if url.startswith('http://'):
        url = 'https://' + url[7:]

    filename = ''
    if '/wiki/File:' in url:
        filename = url.split('/wiki/File:')[-1]
    elif '/wiki/Special:FilePath/' in url:
        filename = url.split('/wiki/Special:FilePath/')[-1].split('?')[0]

    if filename:
        filename = unquote(filename).replace(' ', '_')
        return ('https://commons.wikimedia.org/wiki/Special:FilePath/'
                + quote(filename, safe=''))
    return url

from vrti_schema import (
    VRTI_CONFIG, VRTIPerson,
    DIB_GRAPH, PLACES_GRAPH,
    GENDER_URI, century_uri, years_to_centuries, expand_place_name,
    VRTI_PREFIXES
)
from hybrid_retriever import RetrievalResult

# ── SPARQL prefix block used in every query ────────────────────────────────────
_PFX = """PREFIX crm: <http://erlangen-crm.org/current/>
PREFIX vrti: <https://www.w3id.org/virtual-treasury/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>"""

_DIB    = f"<{DIB_GRAPH}>"
_PLACES = f"<{PLACES_GRAPH}>"

# GeoSPARQL namespace shortcuts for WKT coordinate extraction
_GEO_HAS_GEOM = "<http://www.opengis.net/ont/geosparql#hasGeometry>"
_GEO_AS_WKT   = "<http://www.opengis.net/ont/geosparql#asWKT>"

# Shared OPTIONAL blocks
_OPT_BIRTH = f"""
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
            GRAPH {_PLACES} {{
                ?birthPlaceRes rdfs:label ?birthPlace .
                FILTER(LANG(?birthPlace) = "en")
                OPTIONAL {{ ?birthPlaceRes {_GEO_HAS_GEOM}/{_GEO_AS_WKT} ?birthWkt . }}
                OPTIONAL {{
                    ?birthPlaceRes crm:P89_falls_within ?birthCountyRes .
                    ?birthCountyRes rdfs:label ?birthCounty .
                    FILTER(LANG(?birthCounty) = "en")
                    OPTIONAL {{
                        ?birthCountyRes crm:P89_falls_within ?birthProvinceRes .
                        ?birthProvinceRes rdfs:label ?birthProvince .
                        FILTER(LANG(?birthProvince) = "en")
                    }}
                }}
            }}
        }}
    }}"""

_OPT_DEATH = f"""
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
            GRAPH {_PLACES} {{
                ?deathPlaceRes rdfs:label ?deathPlace .
                FILTER(LANG(?deathPlace) = "en")
                OPTIONAL {{ ?deathPlaceRes {_GEO_HAS_GEOM}/{_GEO_AS_WKT} ?deathWkt . }}
                OPTIONAL {{
                    ?deathPlaceRes crm:P89_falls_within ?deathCountyRes .
                    ?deathCountyRes rdfs:label ?deathCounty .
                    FILTER(LANG(?deathCounty) = "en")
                    OPTIONAL {{
                        ?deathCountyRes crm:P89_falls_within ?deathProvinceRes .
                        ?deathProvinceRes rdfs:label ?deathProvince .
                        FILTER(LANG(?deathProvince) = "en")
                    }}
                }}
            }}
        }}
    }}"""

_OPT_FLORUIT = """
    OPTIONAL {
        ?floruitEvent crm:P2_has_type vrti:Floruit ;
                      crm:P4_has_time-span ?floruitSpan ;
                      (crm:P12_occurred_in_the_presence_of | crm:P11_had_participant) ?person .
        ?floruitSpan crm:P81a_end_of_the_begin ?floruitLower ;
                     crm:P82b_end_of_the_end   ?floruitUpper .
    }"""


class VRTIKGRetriever:
    """SPARQL retriever for VRTI-KG biographical and place data."""

    def __init__(self, cache_ttl: int = 3600):
        self.endpoint     = VRTI_CONFIG['endpoint']
        self.timeout      = VRTI_CONFIG['timeout']
        self.retry_attempts = VRTI_CONFIG['retry_attempts']
        self.cache_ttl    = cache_ttl
        self.cache: Dict  = {}
        self._wikidata_cache: Dict = {}   # QID → bio dict (persists for session)
        self.last_query: Optional[str] = None
        # Pooled HTTP sessions — reusing TCP/TLS connections saves ~0.3-0.8s
        # per request vs. a fresh handshake every call.
        self._http = requests.Session()
        # Wikimedia API policy: cloud/datacenter IPs (e.g. HF Spaces) get
        # aggressively rate-limited unless the User-Agent is descriptive and
        # includes contact info. A bare product token gets 429s on shared IPs.
        self._http.headers.update({'User-Agent': (
            'GraphWizIreland/1.0 '
            '(https://huggingface.co/spaces/hirthickraj2015/graphwiz-ireland; '
            'hirthickraj2015@gmail.com) requests/2.x'
        )})
        # ── Circuit breaker ────────────────────────────────────────────────
        # When the VRTI endpoint is down (e.g. HTTP 503 maintenance), every
        # query used to burn 4 search strategies × retries against a dead
        # server. After _CB_THRESHOLD consecutive failures we skip VRTI
        # entirely for _CB_COOLDOWN seconds, then probe again.
        self._cb_failures   = 0
        self._cb_open_until = 0.0
        # Trip on the FIRST stall (timeout/5xx). One slow strategy is enough to
        # know the endpoint is unhealthy right now; don't pay the timeout again
        # on the remaining strategies or the next user's query.
        self._CB_THRESHOLD  = 1
        self._CB_COOLDOWN   = 120   # seconds before re-probing a dead endpoint
        # Hard wall-clock budget for a single multi-strategy name search, so a
        # slow-but-succeeding endpoint (responds just under the timeout with no
        # results) can't run all four strategies back to back.
        self._NAME_SEARCH_BUDGET_S = 8
        print(f"[INFO] VRTIKGRetriever initialised  endpoint={self.endpoint}")

    @property
    def endpoint_down(self) -> bool:
        """True while the circuit breaker is open (endpoint considered down)."""
        return time.time() < self._cb_open_until

    # ── Public query methods ───────────────────────────────────────────────────

    def query_person_by_name(self, name: str, limit: int = 10) -> List[Dict]:
        """Find people whose full name matches *name* (case-insensitive).

        Strategy (tried in order, stops at first non-empty result):
        1. Exact surname-first match: "Pearse, Patrick" for query "Patrick Pearse"
        2. Surname-starts-with: STRSTARTS(?fullName, "Pearse") — avoids "O'Malley, Patrick Pearse"
        3. General CONTAINS — ORDER BY STRLEN so shorter (more exact) names rank first
        4. Apostrophe-stripped fallback for Irish names like "OConnell"
        """
        safe = name.replace('"', '').lower().strip()

        # Wall-clock budget across all strategies: if the endpoint is slow but
        # not failing (so the circuit breaker hasn't tripped), stop trying
        # further strategies once we've spent too long. Prevents a slow Virtuoso
        # from running all four queries back to back.
        _start = time.time()
        def _budget_exhausted() -> bool:
            if time.time() - _start > self._NAME_SEARCH_BUDGET_S:
                print(f"[WARN] VRTI name search budget "
                      f"({self._NAME_SEARCH_BUDGET_S}s) exhausted for {name!r}; "
                      f"skipping remaining strategies")
                return True
            return self.endpoint_down

        results: List[Dict] = []

        # ── Strategy 1: exact "Surname, Forename" reversal ───────────────────
        parts = safe.split()
        if len(parts) >= 2:
            # Try "LastWord, RestOfWords" — covers "Patrick Pearse" → "pearse, patrick"
            surname_first = f"{parts[-1]}, {' '.join(parts[:-1])}"
            filt_exact = f'FILTER(LCASE(?fullName) = "{surname_first}")'
            results = self._run_person_query(filt_exact, limit)
            if results:
                return results

            # ── Strategy 2: surname-starts-with (blocks "O'Malley, Patrick Pearse") ──
            # Most specific word is the last: "Pearse" filters to Pearse* family
            if not _budget_exhausted():
                last_word = parts[-1]
                filt_sw = (
                    f'FILTER(STRSTARTS(LCASE(?fullName), "{last_word},") || '
                    f'STRSTARTS(LCASE(?fullName), "{last_word} "))'
                )
                results = self._run_person_query(filt_sw, limit)
                if results:
                    return results

        # ── Strategy 3: general CONTAINS (ORDER BY STRLEN already prefers short names) ──
        if not _budget_exhausted():
            filt = f'FILTER(CONTAINS(LCASE(?fullName), "{safe}"))'
            results = self._run_person_query(filt, limit)
            if results:
                return results

        # ── Strategy 4: apostrophe-stripped fallback ──────────────────────────
        if "'" in safe and not _budget_exhausted():
            safe_stripped = safe.replace("'", '').replace('  ', ' ').strip()
            filt2 = (
                f'FILTER(CONTAINS(LCASE(REPLACE(STR(?fullName), "\'", "")), "{safe_stripped}"))'
            )
            results = self._run_person_query(filt2, limit)

        return results

    def count_people_by_surname(self, surname: str, max_examples: int = 8) -> List[RetrievalResult]:
        """Return a VRTI-grounded COUNT of DIB people with the given surname.

        Answers 'how many <surname>s are there?' from the Dictionary of Irish
        Biography itself, so the number is grounded in VRTI rather than guessed
        from Wikipedia. Returns a summary result with the true total, followed by
        one result per example person — each citing that person's REAL Dictionary
        of Irish Biography page and VRTI Knowledge Graph node (no generic links).
        Returns [] if no such surname is found.
        """
        safe = (surname or '').replace('"', '').replace('\\', '').lower().strip()
        if not safe:
            return []

        # 1) True total across the whole DIB graph.
        count_q = f"""{_PFX}

SELECT (COUNT(DISTINCT ?person) AS ?total)
FROM {_DIB}
WHERE {{
    ?person a crm:E21_Person ; crm:P1_is_identified_by ?nr .
    ?nr crm:P2_has_type vrti:Name ; rdfs:label ?fullName .
    FILTER(STRSTARTS(LCASE(?fullName), "{safe},"))
}}"""
        crows = self.execute_sparql(count_q)
        try:
            total = int(crows[0].get('total', '0') or 0)
        except (TypeError, ValueError, IndexError):
            total = 0
        if total == 0:
            return []

        # 2) Example people WITH their real per-person links (VRTI node + DIB page).
        people_q = f"""{_PFX}

SELECT ?person ?fullName (SAMPLE(?d) AS ?dib)
FROM {_DIB}
WHERE {{
    ?person a crm:E21_Person ; crm:P1_is_identified_by ?nr .
    ?nr crm:P2_has_type vrti:Name ; rdfs:label ?fullName .
    OPTIONAL {{ ?person crm:P71i_is_listed_in ?d }}
    FILTER(STRSTARTS(LCASE(?fullName), "{safe},"))
}}
GROUP BY ?person ?fullName
ORDER BY ?fullName
LIMIT {max_examples}"""
        people = self.execute_sparql(people_q) or []

        def _flip(name: str) -> str:
            parts = [p.strip() for p in name.split(',')]
            return f"{parts[1]} {parts[0]}" if len(parts) == 2 and parts[1] else name

        disp = surname.strip().title()
        names = [_flip(p.get('fullName', '')) for p in people if p.get('fullName')]

        summary = (f"The Dictionary of Irish Biography (part of the Virtual Treasury "
                   f"of Ireland) records {total} "
                   f"{'person' if total == 1 else 'people'} with the surname {disp}.")
        if names:
            extra = f", and {total - len(names)} others" if total > len(names) else ""
            summary += " They include " + ", ".join(names) + extra + "."

        results = [RetrievalResult(
            chunk_id       = f"vrti_count_{hashlib.md5(safe.encode()).hexdigest()[:12]}",
            text           = summary,
            source_title   = f"Dictionary of Irish Biography — surname {disp} ({total} entries)",
            source_url     = "",            # no misleading link; the per-person rows carry the real links
            semantic_score = 0.995,
            keyword_score  = 0.995,
            combined_score = 0.995,
            community_id   = -1,
            rank           = 1,
            source_type    = "vrti-kg",
            vrti_uri       = "",
            person_name    = disp,
        )]
        for i, p in enumerate(people):
            nm  = _flip(p.get('fullName', ''))
            dib = p.get('dib', '') or ''
            puri = p.get('person', '') or ''
            results.append(RetrievalResult(
                chunk_id       = f"vrti_person_{hashlib.md5((puri + str(i)).encode()).hexdigest()[:12]}",
                text           = (f"{nm} is one of the people with the surname {disp} "
                                  f"recorded in the Dictionary of Irish Biography."),
                source_title   = f"Dictionary of Irish Biography – {nm}",
                source_url     = dib if dib.startswith('http') else '',
                semantic_score = 0.95 - i * 0.01,
                keyword_score  = 0.95 - i * 0.01,
                combined_score = 0.95 - i * 0.01,
                community_id   = -1,
                rank           = i + 2,
                source_type    = "vrti-kg",
                vrti_uri       = puri if puri.startswith('http') else '',
                person_name    = nm,
            ))
        return results

    def query_people_by_era(self, era_keyword: str, limit: int = 20) -> List[Dict]:
        """
        Find people by era keyword matched against VRTI_ERA URI.
        era_keyword examples: "medieval", "modern", "early-modern"
        """
        safe = era_keyword.replace('"', '').lower()
        filt = f'FILTER(CONTAINS(LCASE(STR(?era)), "{safe}"))'
        return self._run_person_query(filt, limit)

    def query_people_by_century(self, century_number: int, limit: int = 20) -> List[Dict]:
        """
        Find people active in a specific century using the vrti:century property.
        This is the PREFERRED method for century/decade queries.
        century_number: 19 = 19th century (1800-1899), 20 = 20th century, etc.
        """
        uri = century_uri(century_number)
        filt = f'?person vrti:century <{uri}> .'
        return self._run_person_query(filt, limit, required=True)

    def query_people_by_year_range(
        self, start_year: int, end_year: int, limit: int = 25
    ) -> List[Dict]:
        """
        Find people who lived within a year range.
        Uses century URI (fast, indexed) OR birth year SUBSTR fallback.
        """
        centuries = years_to_centuries(start_year, end_year)
        if len(centuries) == 1:
            century_filter = f'?person vrti:century <{century_uri(centuries[0])}>  .'
        else:
            uris = ", ".join(f"<{century_uri(c)}>" for c in centuries)  # IN() needs commas
            century_filter = f'?person vrti:century ?cent . FILTER(?cent IN ({uris}))'

        # Also allow birth year range as alternative (catches edge cases)
        filt = f"""{{
        {century_filter}
    }} UNION {{
        ?birthEvent a crm:E67_Birth ;
                    crm:P98_brought_into_life ?person ;
                    crm:P4_has_time-span ?bsRange .
        ?bsRange crm:P82b_end_of_the_end ?byRange .
        FILTER(
            SUBSTR(STR(?byRange), 1, 4) >= "{start_year}" &&
            SUBSTR(STR(?byRange), 1, 4) <= "{end_year}"
        )
    }}"""
        return self._run_person_query(filt, limit, required=True)

    def query_people_by_gender(
        self,
        gender: str,           # 'male' or 'female'
        century: Optional[int] = None,
        limit: int = 20
    ) -> List[Dict]:
        """Find people by gender, optionally filtered by century."""
        g_uri = GENDER_URI.get(gender.lower())
        if not g_uri:
            return []
        lines = [f'?person crm:P2_has_type <{g_uri}> .']
        if century:
            lines.append(f'?person vrti:century <{century_uri(century)}> .')
        filt = "\n    ".join(lines)
        return self._run_person_query(filt, limit, required=True)

    def query_people_born_in(self, place_keywords: List[str], limit: int = 20) -> List[Dict]:
        """Find people born in a place.
        Uses a single OR-logic query across ALL keyword aliases — critical for
        province/county queries like "Munster" that expand to 6 county names."""
        if not place_keywords:
            return []
        or_filter = " || ".join(
            f'CONTAINS(LCASE(?bornPlaceLabel), "{kw.replace(chr(34), "").lower()}")'
            for kw in place_keywords[:8]
        )
        filt = f"""?birthEvent a crm:E67_Birth ;
                    crm:P98_brought_into_life ?person ;
                    crm:P7_took_place_at ?bornPlaceRes .
    GRAPH {_PLACES} {{
        ?bornPlaceRes rdfs:label ?bornPlaceLabel .
        FILTER(LANG(?bornPlaceLabel) = "en")
        FILTER({or_filter})
    }}"""
        return self._run_person_query(filt, limit, required=True)

    def query_people_died_in(self, place_keywords: List[str], limit: int = 20) -> List[Dict]:
        """Find people who died in a place.
        Uses a single OR-logic query across ALL keyword aliases."""
        if not place_keywords:
            return []
        or_filter = " || ".join(
            f'CONTAINS(LCASE(?diedPlaceLabel), "{kw.replace(chr(34), "").lower()}")'
            for kw in place_keywords[:8]
        )
        filt = f"""?deathEvent a crm:E69_Death ;
                    crm:P93_took_out_of_existence ?person ;
                    crm:P7_took_place_at ?diedPlaceRes .
    GRAPH {_PLACES} {{
        ?diedPlaceRes rdfs:label ?diedPlaceLabel .
        FILTER(LANG(?diedPlaceLabel) = "en")
        FILTER({or_filter})
    }}"""
        return self._run_person_query(filt, limit, required=True)

    def query_people_lived_in(self, place_keywords: List[str], limit: int = 20) -> List[Dict]:
        """Find people born OR died in a place.
        Uses a single OR-logic UNION query across ALL keyword aliases.
        Critical for province queries like "Munster" (6 counties), "Ulster" (9 counties)."""
        if not place_keywords:
            return []
        or_filter = " || ".join(
            f'CONTAINS(LCASE(?assocLabel), "{kw.replace(chr(34), "").lower()}")'
            for kw in place_keywords[:8]
        )
        filt = f"""{{
        ?birthEvent a crm:E67_Birth ;
                    crm:P98_brought_into_life ?person ;
                    crm:P7_took_place_at ?assocPlace .
    }} UNION {{
        ?deathEvent a crm:E69_Death ;
                    crm:P93_took_out_of_existence ?person ;
                    crm:P7_took_place_at ?assocPlace .
    }}
    GRAPH {_PLACES} {{
        ?assocPlace rdfs:label ?assocLabel .
        FILTER(LANG(?assocLabel) = "en")
        FILTER({or_filter})
    }}"""
        return self._run_person_query(filt, limit, required=True)

    def query_people_by_wikidata_qids(
        self, wikidata_qids: List[str], limit: int = 25
    ) -> List[Dict]:
        """Find VRTI persons whose owl:sameAs matches any of the given Wikidata QIDs.

        Used for occupation-based queries: Wikidata supplies the QIDs for Irish people
        with a given occupation (P106), then we pull full DIB entries from VRTI.
        """
        if not wikidata_qids:
            return []
        # Build VALUES clause — Wikidata entity URIs
        wd_base = "https://www.wikidata.org/entity/"
        values = " ".join(
            f"<{wid if wid.startswith('http') else wd_base + wid}>"
            for wid in wikidata_qids[:60]   # cap to avoid oversized queries
        )
        filt = f"VALUES ?wikidata {{ {values} }}\n    ?person owl:sameAs ?wikidata ."
        return self._run_person_query(filt, limit, required=True)

    def query_place_by_name(self, place_name: str, limit: int = 10) -> List[Dict]:
        """Query the present-day-places graph for a place label.

        Returns the place URI, type, Irish-language name, external sameAs links
        (Logainm / GeoNames), and the Irish Grid reference (square + within-square
        easting/northing) used to plot the place on the map. Results are ordered
        so the most exact (shortest) label comes first.
        """
        keywords = expand_place_name(place_name)
        for kw in keywords:
            safe = kw.replace('"', '').lower()
            query = f"""{_PFX}

SELECT ?place ?placeName
       (SAMPLE(?pt)    AS ?placeType)
       (SAMPLE(?irish) AS ?irishName)
       (SAMPLE(?e)     AS ?easting)
       (SAMPLE(?n)     AS ?northing)
       (SAMPLE(?sq)    AS ?square)
       (GROUP_CONCAT(DISTINCT ?sa; separator=" ") AS ?sameAs)
FROM {_PLACES}
WHERE {{
    ?place rdfs:label ?placeName .
    FILTER(LANG(?placeName) = "en")
    FILTER(CONTAINS(LCASE(?placeName), "{safe}"))
    OPTIONAL {{ ?place crm:P2_has_type ?pt }}
    OPTIONAL {{ ?place rdfs:label ?irish . FILTER(LANG(?irish) = "ga") }}
    OPTIONAL {{ ?place owl:sameAs ?sa }}
    OPTIONAL {{
        ?place <http://www.opengis.net/ont/geosparql#hasGeometry> ?g .
        ?g <http://data.logainm.ie/ontology/easting>  ?e ;
           <http://data.logainm.ie/ontology/northing> ?n ;
           <http://data.logainm.ie/ontology/square>   ?sq .
    }}
}}
GROUP BY ?place ?placeName
ORDER BY STRLEN(?placeName)
LIMIT {limit}"""
            results = self.execute_sparql(query)
            if results:
                return results
        return []

    # ── SPARQL execution ───────────────────────────────────────────────────────

    def execute_sparql(self, query: str, use_cache: bool = True) -> List[Dict]:
        """Execute a raw SPARQL query against the VRTI endpoint.

        Includes a circuit breaker: while the endpoint is down, calls return
        [] instantly instead of hammering a dead server with retries.
        """
        self.last_query = query

        if self.endpoint_down:
            return []

        if use_cache:
            h = self._hash(query)
            cached = self._cache_get(h)
            if cached is not None:
                return cached

        for attempt in range(self.retry_attempts):
            _t0 = time.time()
            try:
                resp = self._http.post(
                    self.endpoint,
                    data={
                        'query':  query,
                        'format': 'application/sparql-results+json',
                    },
                    headers={'Accept': 'application/sparql-results+json'},
                    timeout=self.timeout
                )
                print(f"[TIME] VRTI SPARQL {resp.status_code} in "
                      f"{time.time() - _t0:.2f}s", flush=True)
                # 5xx = endpoint down/maintenance → don't retry, trip breaker
                if resp.status_code >= 500:
                    self._cb_record_failure(f"HTTP {resp.status_code}")
                    return []
                resp.raise_for_status()
                bindings = resp.json()['results']['bindings']
                results  = self._parse_bindings(bindings)

                self._cb_failures = 0   # healthy again
                if use_cache:
                    self._cache_set(self._hash(query), results)

                return results

            except Exception as exc:
                if attempt < self.retry_attempts - 1:
                    print(f"[WARN] VRTI attempt {attempt+1} failed: {exc}. Retrying…")
                    time.sleep(1)
                else:
                    print(f"[ERROR] VRTI query failed after {self.retry_attempts} attempts: {exc}")
                    self._cb_record_failure(str(exc))
                    return []
        return []

    def _cb_record_failure(self, reason: str):
        """Count a hard endpoint failure; open the circuit breaker at threshold."""
        self._cb_failures += 1
        if self._cb_failures >= self._CB_THRESHOLD:
            self._cb_open_until = time.time() + self._CB_COOLDOWN
            print(f"[WARN] VRTI endpoint marked DOWN for {self._CB_COOLDOWN}s "
                  f"({self._cb_failures} consecutive failures; last: {reason})")

    # ── Result formatting ──────────────────────────────────────────────────────

    def format_as_retrieval_result(
        self,
        sparql_results: List[Dict],
        query: str,
        base_score: float = 0.95,
        enrich_top: int = 10,
    ) -> List[RetrievalResult]:
        """Convert SPARQL person results → RetrievalResult for the RAG pipeline.

        Wikidata enrichment calls are fired in parallel (ThreadPoolExecutor)
        and ONLY for the first `enrich_top` persons. Results are ranked by
        the SPARQL ORDER BY, and the synthesis stage uses at most ~10
        contexts — enriching all 20-25 rows of a list query previously cost
        up to 50 extra HTTP round-trips per question for data that was
        thrown away.
        """

        def _clean_wkt(raw: str) -> str:
            return raw.split('^^')[0].strip().strip('"') if raw else ''

        def _build_person(row: Dict) -> Optional[VRTIPerson]:
            try:
                fn = row.get('forename', '')
                sn = row.get('surname', '')
                full_raw = row.get('fullName', 'Unknown')
                display_name = f"{fn} {sn}" if fn and sn else (fn or full_raw)
                return VRTIPerson(
                    person_uri       = row.get('person', ''),
                    full_name        = display_name,
                    era              = row.get('era') or None,
                    century          = row.get('century') or None,
                    wikidata_uri     = row.get('wikidata') or None,
                    dib_uri          = row.get('dib') or None,
                    gender           = row.get('gender') or None,
                    floruit_lower    = row.get('floruitLower') or None,
                    floruit_upper    = row.get('floruitUpper') or None,
                    birth_places     = row.get('birthPlaces') or None,
                    death_places     = row.get('deathPlaces') or None,
                    birth_year       = row.get('birthYear') or None,
                    death_year       = row.get('deathYear') or None,
                    birth_year_early = row.get('birthYearEarly') or None,
                    death_year_early = row.get('deathYearEarly') or None,
                    portrait_url     = normalise_commons_url(
                                           row.get('portraitUrl') or '') or None,
                    forename         = fn or None,
                    surname          = sn or None,
                    birth_county     = row.get('birthCounties') or None,
                    birth_province   = row.get('birthProvinces') or None,
                    death_county     = row.get('deathCounties') or None,
                    death_province   = row.get('deathProvinces') or None,
                    birth_wkt        = _clean_wkt(row.get('birthWkt', '')) or None,
                    death_wkt        = _clean_wkt(row.get('deathWkt', '')) or None,
                )
            except Exception as exc:
                print(f"[WARN] _build_person: {exc}")
                return None

        # Build person objects first (fast, local)
        persons = [_build_person(row) for row in sparql_results]
        persons = [p for p in persons if p is not None]

        # Pre-warm Wikidata cache in parallel — only for the top persons that
        # can actually reach the synthesis context (max 8 threads).
        wikidata_uris = [p.wikidata_uri
                         for p in persons[:enrich_top] if p.wikidata_uri]
        if wikidata_uris:
            with ThreadPoolExecutor(max_workers=min(8, len(wikidata_uris))) as ex:
                futures = {ex.submit(self._fetch_wikidata_bio, uri): uri
                           for uri in wikidata_uris}
                for fut in as_completed(futures):
                    try:
                        fut.result()   # result is already stored in _wikidata_cache
                    except Exception:
                        pass

        # Now build text for all persons (Wikidata data already cached)
        out = []
        for i, person in enumerate(persons):
            try:
                text       = self._build_text(person)
                source_url = person.dib_uri or person.wikidata_uri or person.person_uri or ''

                # Portrait: use VRTI image first; fall back to Wikidata P18 image
                portrait = person.portrait_url or ''
                if not portrait and person.wikidata_uri:
                    wid = person.wikidata_uri.split('/')[-1]
                    wk  = self._wikidata_cache.get(wid, {})
                    portrait = wk.get('image_url', '')

                out.append(RetrievalResult(
                    chunk_id     = f"vrti_{hashlib.md5(person.person_uri.encode()).hexdigest()[:12]}",
                    text         = text,
                    source_title = f"Dictionary of Irish Biography – {person.full_name}",
                    source_url   = source_url,
                    semantic_score = base_score,
                    keyword_score  = base_score,
                    combined_score = base_score,
                    community_id   = -1,
                    rank           = i + 1,
                    source_type    = "vrti-kg",
                    vrti_uri       = person.person_uri,
                    portrait_url   = portrait,
                    birth_wkt      = person.birth_wkt or "",
                    death_wkt      = person.death_wkt or "",
                    person_name    = person.full_name,
                ))
            except Exception as exc:
                print(f"[WARN] format_as_retrieval_result: {exc}")
        return out

    def format_place_results(
        self,
        place_results: List[Dict],
        query: str,
        base_score: float = 0.95
    ) -> List[RetrievalResult]:
        """Convert SPARQL place results → RetrievalResult (with VRTI link + map point)."""
        out = []
        for i, row in enumerate(place_results):
            try:
                place_uri  = row.get('place', '')
                place_name = row.get('placeName', 'Unknown Place')
                ptype_raw  = row.get('placeType', '')
                ptype      = (ptype_raw.split('#')[-1]
                              .replace('PresentDay', '')
                              .replace('_', ' ').strip())
                irish_name = row.get('irishName', '')

                # Map point from the Irish Grid reference (square + E/N)
                place_wkt = irish_grid_point_wkt(
                    row.get('square', ''), row.get('easting', ''), row.get('northing', '')
                )

                type_phrase = f"a {ptype.lower()}" if ptype else "a place"
                text = (f"{place_name} is {type_phrase} in Ireland, recorded in the "
                        f"Virtual Treasury of Ireland (Dictionary of Irish Biography "
                        f"place data).")
                if irish_name:
                    text += f" Its Irish-language name is {irish_name}."
                if place_wkt:
                    text += " Its geographic location is recorded in the VRTI Knowledge Graph."

                source_url = place_uri if place_uri.startswith('http') else ''
                out.append(RetrievalResult(
                    chunk_id     = f"vrti_place_{hashlib.md5(place_uri.encode()).hexdigest()[:12]}",
                    text         = text,
                    source_title = f"VRTI Places – {place_name}",
                    source_url   = source_url,
                    semantic_score = base_score,
                    keyword_score  = base_score,
                    combined_score = base_score - i * 0.01,
                    community_id   = -1,
                    rank           = i + 1,
                    source_type    = "vrti-kg-place",
                    vrti_uri       = source_url,     # enables the "View in KG Explorer" link
                    place_wkt      = place_wkt,       # enables the map marker
                    person_name    = place_name,      # marker label
                ))
            except Exception as exc:
                print(f"[WARN] format_place_results: {exc}")
        return out

    # ── Wikidata HTTP helper ────────────────────────────────────────────────────

    def _wd_get(self, params: Dict, retries: int = 2) -> Optional[Dict]:
        """GET wikidata.org/w/api.php with 429-aware retries.

        Shared datacenter IPs (HF Spaces) routinely receive HTTP 429 or an
        HTML block page (which breaks .json()). Honour Retry-After (capped)
        and retry briefly instead of failing the whole enrichment.
        """
        for attempt in range(retries + 1):
            try:
                resp = self._http.get(
                    "https://www.wikidata.org/w/api.php",
                    params=params, timeout=5
                )
                if resp.status_code == 429:
                    if attempt < retries:
                        try:
                            wait = float(resp.headers.get('Retry-After') or 1.0)
                        except ValueError:
                            wait = 1.0
                        time.sleep(min(wait, 3.0))
                        continue
                    print("[WARN] Wikidata 429 rate-limit persisted after retries")
                    return None
                resp.raise_for_status()
                return resp.json()
            except ValueError:          # non-JSON body (block/captcha page)
                if attempt < retries:
                    time.sleep(1.0)
                    continue
                print("[WARN] Wikidata returned non-JSON response (blocked?)")
                return None
            except Exception as exc:
                if attempt < retries:
                    time.sleep(0.5)
                    continue
                print(f"[WARN] Wikidata request failed: {exc}")
                return None
        return None

    # ── Wikidata-direct fallback (used when VRTI endpoint is down/empty) ───────

    def wikidata_person_fallback(
        self, name: str, query: str, base_score: float = 0.90
    ) -> List[RetrievalResult]:
        """Build a biographical RetrievalResult straight from Wikidata.

        Keeps portraits and core biographical facts working while the VRTI
        SPARQL endpoint is unavailable (it returns HTTP 503 during
        maintenance windows). Two cheap requests: entity search + bio fetch
        (the bio fetch is cached per QID for the session).
        """
        data = self._wd_get({'action': 'wbsearchentities', 'search': name,
                             'language': 'en', 'type': 'item', 'limit': 5,
                             'format': 'json'})
        if data is None:
            print(f"[WARN] Wikidata person search unavailable for '{name}'")
            return []
        hits = data.get('search', [])

        # Score candidates — this is an Ireland-focused app, so prefer the
        # Irish figure over same-named people elsewhere (e.g. "Daniel
        # O'Connell" must resolve to the Liberator, not a San Francisco
        # journalist). Exact label match and Irish descriptions win.
        name_l = name.lower()

        def _hit_score(h: Dict) -> float:
            desc = (h.get('description') or '').lower()
            lbl  = (h.get('label') or '').lower()
            if 'disambiguation' in desc or 'wikimedia' in desc:
                return -1.0
            s = 0.0
            if lbl == name_l:
                s += 2.0
            elif name_l in lbl or lbl in name_l:
                s += 1.0
            if 'irish' in desc or 'ireland' in desc:
                s += 3.0
            if any(k in desc for k in (
                    'politician', 'political', 'revolutionary', 'nationalist',
                    'leader', 'writer', 'poet', 'patriot', 'rebel', 'bishop',
                    'historian', 'chieftain', 'king', 'saint')):
                s += 0.5
            return s

        scored = sorted(((h, _hit_score(h)) for h in hits),
                        key=lambda t: t[1], reverse=True)
        scored = [(h, s) for h, s in scored if s >= 0]
        if not scored:
            return []

        # Tie-break by notability: same-named Irish figures are common
        # (e.g. THREE Irish "Daniel O'Connell"s on Wikidata). Fetch sitelink
        # counts for the top candidates in ONE batched request — the famous
        # one has dozens of Wikipedia articles, the obscure ones almost none.
        best_score = scored[0][1]
        contenders = [h for h, s in scored if s >= best_score - 1.0][:3]
        hit = contenders[0]
        if len(contenders) > 1:
            ids = '|'.join(c['id'] for c in contenders)
            sl_resp = self._wd_get({'action': 'wbgetentities', 'ids': ids,
                                    'props': 'sitelinks', 'format': 'json'})
            if sl_resp:
                def _n_links(h):
                    return len(sl_resp.get('entities', {})
                               .get(h['id'], {}).get('sitelinks', {}))
                hit = max(contenders, key=_n_links)
            # else: keep first contender

        qid   = hit['id']
        label = hit.get('label', name)
        bio   = self._fetch_wikidata_bio(f"https://www.wikidata.org/entity/{qid}")

        # ── Compose context text ───────────────────────────────────────────
        desc  = bio.get('description') or hit.get('description') or ''
        lines = [f"{label} — {desc}." if desc else f"{label}: Irish historical figure."]
        lines.append("")
        lines.append("SOURCE: Wikidata")
        if bio.get('occupations'):
            lines.append(f"Occupation(s): {', '.join(bio['occupations'])}")
        if bio.get('positions'):
            lines.append(f"Positions held: {', '.join(bio['positions'])}")
        if bio.get('parties'):
            lines.append(f"Political party / affiliation: {', '.join(bio['parties'])}")
        if bio.get('notable_works'):
            lines.append(f"Notable works: {', '.join(bio['notable_works'])}")
        b, d = bio.get('birth_date', ''), bio.get('death_date', '')
        if b and d:
            lines.append(f"Lived: {b[:4]} – {d[:4]}")
        elif b:
            lines.append(f"Born: {b[:4]}")
        if bio.get('place_of_birth'):
            lines.append(f"Place of birth: {bio['place_of_birth']}")
        if bio.get('place_of_death'):
            lines.append(f"Place of death: {bio['place_of_death']}")

        return [RetrievalResult(
            chunk_id       = f"wd_{qid}",
            text           = "\n".join(lines),
            source_title   = f"Wikidata – {label}",
            source_url     = f"https://www.wikidata.org/wiki/{qid}",
            semantic_score = base_score,
            keyword_score  = base_score,
            combined_score = base_score,
            community_id   = -1,
            rank           = 1,
            source_type    = "wikidata-bio",
            vrti_uri       = "",
            portrait_url   = bio.get('image_url', ''),
            birth_wkt      = "",
            death_wkt      = "",
            person_name    = label,
        )]

    def clear_cache(self):
        self.cache = {}

    def get_cache_stats(self) -> Dict:
        valid = sum(1 for _, (_, ts) in self.cache.items()
                    if time.time() - ts < self.cache_ttl)
        return {
            'total_entries': len(self.cache),
            'valid_entries': valid,
            'cache_ttl':     self.cache_ttl
        }

    # ── Private helpers ────────────────────────────────────────────────────────

    def _run_person_query(
        self,
        filter_block: str,
        limit: int,
        required: bool = False
    ) -> List[Dict]:
        """
        Build and run the comprehensive person query with any filter block.

        required=True  → the filter is a required triple pattern (no OPTIONAL wrapping)
        required=False → the filter goes at the end as a WHERE clause FILTER()
        """
        if required:
            req_block = filter_block
            opt_filt  = ""
        else:
            req_block = ""
            opt_filt  = filter_block

        query = f"""{_PFX}

SELECT ?person ?fullName ?gender ?era ?century
       ?birthYear ?birthYearEarly ?deathYear ?deathYearEarly
       ?floruitLower ?floruitUpper
       ?wikidata ?dib
       (SAMPLE(?forename_) AS ?forename)
       (SAMPLE(?surname_)  AS ?surname)
       (SAMPLE(?img)       AS ?portraitUrl)
       (SAMPLE(?birthWkt)  AS ?birthWkt)
       (SAMPLE(?deathWkt)  AS ?deathWkt)
       (GROUP_CONCAT(DISTINCT ?birthPlace;    separator=", ") AS ?birthPlaces)
       (GROUP_CONCAT(DISTINCT ?deathPlace;    separator=", ") AS ?deathPlaces)
       (GROUP_CONCAT(DISTINCT ?birthCounty;   separator=", ") AS ?birthCounties)
       (GROUP_CONCAT(DISTINCT ?birthProvince; separator=", ") AS ?birthProvinces)
       (GROUP_CONCAT(DISTINCT ?deathCounty;   separator=", ") AS ?deathCounties)
       (GROUP_CONCAT(DISTINCT ?deathProvince; separator=", ") AS ?deathProvinces)
FROM {_DIB}
FROM {_PLACES}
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
    OPTIONAL {{ ?person crm:P62i_is_depicted_by ?img }}
    OPTIONAL {{
        ?person crm:P1_is_identified_by ?fnRes .
        ?fnRes crm:P2_has_type vrti:Forename ;
               rdfs:label ?forename_ .
    }}
    OPTIONAL {{
        ?person crm:P1_is_identified_by ?snRes .
        ?snRes crm:P2_has_type vrti:Surname ;
               rdfs:label ?surname_ .
    }}
{_OPT_BIRTH}
{_OPT_DEATH}
{_OPT_FLORUIT}
    {req_block}
    {opt_filt}
}}
GROUP BY ?person ?fullName ?gender ?era ?century
         ?birthYear ?birthYearEarly ?deathYear ?deathYearEarly
         ?floruitLower ?floruitUpper
         ?wikidata ?dib
ORDER BY (IF(BOUND(?wikidata), 0, 1)) (IF(BOUND(?dib), 0, 1)) STRLEN(?fullName) ?fullName
LIMIT {limit}"""

        self.last_query = query
        return self.execute_sparql(query)

    @staticmethod
    def _ordinal(n: int) -> str:
        """Return ordinal suffix for a century number: 1st, 2nd, 3rd, 4th-20th, 21st…"""
        if 11 <= (n % 100) <= 13:
            return f"{n}th"
        return {1: f"{n}st", 2: f"{n}nd", 3: f"{n}rd"}.get(n % 10, f"{n}th")

    @staticmethod
    def _format_date(year_late: Optional[str], year_early: Optional[str] = None) -> str:
        """
        Format a date value from VRTI-KG.
        - If early ≠ late and differ by >2 years → show as range "c.1348–1360"
        - Otherwise → show just year, stripped of month/day
        """
        if not year_late:
            return ""
        late_yr = year_late.strip()[:4]
        if year_early:
            early_yr = year_early.strip()[:4]
            try:
                if abs(int(late_yr) - int(early_yr)) > 2:
                    return f"c.{early_yr}–{late_yr}"
            except ValueError:
                pass
        return late_yr

    def _build_text(self, p: VRTIPerson) -> str:
        """Build rich natural language context string from a VRTIPerson.

        Source priority:
          Dates/places  → VRTI-KG (authoritative), Wikidata as fallback
          Description   → Wikidata (VRTI-KG has no prose descriptions)
          Occupations, Positions, Notable Works → Wikidata
        """
        # ── Wikidata enrichment — CACHE-ONLY lookup ───────────────────────────
        # The parallel pre-warm in format_as_retrieval_result populates the
        # cache for the top persons. Anyone not pre-warmed gets VRTI-only text;
        # fetching here serially used to add 1-2s per extra person.
        wk: Dict = {}
        if p.wikidata_uri:
            wid = p.wikidata_uri.split('/')[-1]
            wk = self._wikidata_cache.get(wid) or {}

        # ── VRTI dates/places are primary; Wikidata fills gaps ─────────────────
        birth_yr    = self._format_date(p.birth_year or wk.get('birth_date'), p.birth_year_early)
        death_yr    = self._format_date(p.death_year or wk.get('death_date'), p.death_year_early)

        # Build enriched place strings — town, county, province
        def _enrich_place(town: Optional[str], county: Optional[str], province: Optional[str],
                          wk_fallback: str) -> str:
            parts = []
            if town:
                parts.append(town.split(', ')[0])   # take first if multiple
            if county and county not in (town or ''):
                parts.append(county.split(', ')[0])
            if province and province not in (county or '') and province not in (town or ''):
                parts.append(province.split(', ')[0])
            if parts:
                return ', '.join(parts)
            return wk_fallback or ''

        birth_place = _enrich_place(
            p.birth_places, p.birth_county, p.birth_province,
            wk.get('place_of_birth', '')
        ).strip()
        death_place = _enrich_place(
            p.death_places, p.death_county, p.death_province,
            wk.get('place_of_death', '')
        ).strip()

        # ── Era / century label ────────────────────────────────────────────────
        era_phrase = ""
        if p.era:
            key = p.era.split('#')[-1]
            era_phrase = f" ({key.replace('-', ' ')})"
        elif p.century:
            c_num_str = p.century.split('/c')[-1]
            try:
                era_phrase = f" ({self._ordinal(int(c_num_str))} century)"
            except ValueError:
                era_phrase = f" ({c_num_str}th century)"

        # ── Gender label (for text context) ───────────────────────────────────
        gender_label = ""
        if p.gender:
            g = p.gender.split('#')[-1].split('/')[-1].lower()
            gender_label = "Irish man" if g == "male" else ("Irish woman" if g == "female" else "")

        # ── Opening sentence ──────────────────────────────────────────────────
        occ_str = ", ".join(wk['occupations'][:3]) if wk.get('occupations') else ""
        desc    = wk.get('description', '')

        if desc:
            opening = f"{p.full_name} — {desc}{era_phrase}."
        elif occ_str and gender_label:
            opening = f"{p.full_name}: {gender_label}, {occ_str}{era_phrase}."
        elif occ_str:
            opening = f"{p.full_name}: Irish {occ_str}{era_phrase}."
        elif birth_yr and death_yr:
            subj = gender_label or "Irish historical figure"
            opening = f"{p.full_name}: {subj}{era_phrase}, born {birth_yr}, died {death_yr}."
        elif birth_yr:
            subj = gender_label or "Irish historical figure"
            opening = f"{p.full_name}: {subj}{era_phrase}, born {birth_yr}."
        else:
            subj = gender_label or "Irish historical figure"
            opening = f"{p.full_name}: {subj}{era_phrase}."

        # ── Structured fact block ─────────────────────────────────────────────
        lines = [opening, ""]
        lines.append("SOURCE: Dictionary of Irish Biography (VRTI Knowledge Graph)")

        # Occupation(s)
        if wk.get('occupations'):
            lines.append(f"Occupation(s): {', '.join(wk['occupations'])}")

        # Positions held (offices, titles — crucial for politicians, clergy)
        if wk.get('positions'):
            lines.append(f"Positions held: {', '.join(wk['positions'])}")

        # Party / political affiliation
        if wk.get('parties'):
            lines.append(f"Political party / affiliation: {', '.join(wk['parties'])}")

        # Notable works (books, poems, plays — crucial for writers, artists)
        if wk.get('notable_works'):
            lines.append(f"Notable works: {', '.join(wk['notable_works'])}")

        # Employers / organisations (useful for academics, clergy, soldiers)
        if wk.get('employers'):
            lines.append(f"Associated organisations: {', '.join(wk['employers'])}")

        # ── Dates ─────────────────────────────────────────────────────────────
        if birth_yr and death_yr:
            try:
                by = int(birth_yr.replace('c.', '').split('–')[0])
                dy = int(death_yr.replace('c.', '').split('–')[0])
                age = dy - by
                age_str = f" (aged approx. {age})" if 0 < age < 140 else ""
            except Exception:
                age_str = ""
            lines.append(f"Lived: {birth_yr} – {death_yr}{age_str}")
        elif birth_yr:
            lines.append(f"Born: {birth_yr}")
        elif death_yr:
            lines.append(f"Died: {death_yr}")

        # Floruit — PRIMARY evidence for medieval figures with no birth/death dates
        if p.floruit_lower and p.floruit_upper:
            try:
                fl_lo = p.floruit_lower[:4]
                fl_hi = p.floruit_upper[:4]
                fl_label = f"fl. {fl_lo}–{fl_hi}"
                if not birth_yr and not death_yr:
                    # Promote floruit to top of dates section
                    lines.append(f"Active period (floruit — primary date evidence): {fl_label}")
                else:
                    lines.append(f"Active period (floruit): {fl_label}")
            except Exception:
                pass
        elif p.floruit_lower:
            try:
                lines.append(f"Active period (floruit): fl. {p.floruit_lower[:4]}")
            except Exception:
                pass

        # ── Places ────────────────────────────────────────────────────────────
        if birth_place:
            lines.append(f"Place of birth: {birth_place}")
        if death_place:
            lines.append(f"Place of death: {death_place}")

        # ── Era ───────────────────────────────────────────────────────────────
        if p.era:
            era_key   = p.era.split('#')[-1]
            era_label = era_key.replace('-', ' ')
            lines.append(f"Era: {era_label}")

        # Note: portrait_url, dib_uri, wikidata_uri, and person_uri are passed through
        # citation metadata (source_url / vrti_uri fields) — they must NOT appear in
        # the LLM context text because the model copies URLs verbatim into answers.

        return "\n".join(line for line in lines if line is not None)

    def _fetch_wikidata_bio(self, wikidata_uri: str) -> Dict:
        """Fetch supplementary biographical data from Wikidata API.

        Optimised to make at most 2 HTTP requests instead of 5+:
          1. Fetch entity (description + all claims)
          2. Batch-fetch all referenced QID labels in a single request
        Results are cached per Wikidata QID for the lifetime of the retriever.
        """
        if not wikidata_uri:
            return {}
        wid = wikidata_uri.split('/')[-1]
        if not wid.startswith('Q'):
            return {}

        # Session-level cache — avoid duplicate Wikidata calls within the same run
        if wid in self._wikidata_cache:
            return self._wikidata_cache[wid]

        try:
            # ── Request 1: entity description + all claims ────────────────────
            data = self._wd_get({
                'action': 'wbgetentities', 'ids': wid,
                'format': 'json', 'props': 'claims|descriptions',
                'languages': 'en'
            })
            if data is None:
                # transient block/rate-limit — do NOT cache the failure,
                # so a later query can try again
                return {}
            if wid not in data.get('entities', {}):
                self._wikidata_cache[wid] = {}
                return {}

            entity = data['entities'][wid]
            claims = entity.get('claims', {})
            bio: Dict = {}

            if 'descriptions' in entity and 'en' in entity['descriptions']:
                bio['description'] = entity['descriptions']['en']['value']

            # ── Extract dates (no extra request needed) ───────────────────────
            def _get_time(claim_key):
                cl = claims.get(claim_key, [])
                if cl:
                    t = (cl[0].get('mainsnak', {}).get('datavalue', {})
                         .get('value', {}).get('time', ''))
                    return t.replace('+', '').split('T')[0] if t else None
                return None

            bio['birth_date'] = _get_time('P569')
            bio['death_date'] = _get_time('P570')

            # ── P18: image on Wikimedia Commons → direct embeddable URL ──────────
            p18 = claims.get('P18', [])
            if p18:
                img_filename = (p18[0].get('mainsnak', {})
                                .get('datavalue', {}).get('value', ''))
                if img_filename:
                    safe = quote(img_filename.replace(' ', '_'), safe='')
                    bio['image_url'] = (
                        f'https://commons.wikimedia.org/wiki/Special:FilePath/{safe}'
                    )

            # ── Collect all QIDs that need label resolution ───────────────────
            qid_map: Dict[str, Optional[str]] = {}   # qid → label (populated below)

            def _qid_from(claim_key, idx=0):
                cl = claims.get(claim_key, [])
                if len(cl) > idx:
                    return (cl[idx].get('mainsnak', {}).get('datavalue', {})
                            .get('value', {}).get('id'))
                return None

            def _all_qids_from(claim_key, max_n=5):
                return [q for q in [_qid_from(claim_key, i) for i in range(max_n)] if q]

            birth_place_qid  = _qid_from('P19')
            death_place_qid  = _qid_from('P20')
            occ_qids         = _all_qids_from('P106', 5)   # occupations (up to 5)
            position_qids    = _all_qids_from('P39',  4)   # positions held (up to 4)
            notable_wk_qids  = _all_qids_from('P800', 4)   # notable works (up to 4)
            party_qids       = _all_qids_from('P102', 2)   # party membership (up to 2)
            employer_qids    = _all_qids_from('P108', 2)   # employer/org (up to 2)

            for qid in filter(None, [birth_place_qid, death_place_qid]
                              + occ_qids + position_qids + notable_wk_qids
                              + party_qids + employer_qids):
                qid_map[qid] = None

            # ── Request 2: batch fetch ALL needed labels in one call ──────────
            if qid_map:
                batch_ids = '|'.join(qid_map.keys())
                batch_resp = self._wd_get({
                    'action': 'wbgetentities', 'ids': batch_ids,
                    'format': 'json', 'props': 'labels', 'languages': 'en'
                })
                if batch_resp:
                    for qid in qid_map:
                        lbl = (batch_resp.get('entities', {}).get(qid, {})
                               .get('labels', {}).get('en', {}).get('value'))
                        qid_map[qid] = lbl
                # else: labels stay None; facts still usable

            bio['place_of_birth'] = qid_map.get(birth_place_qid) if birth_place_qid else None
            bio['place_of_death'] = qid_map.get(death_place_qid) if death_place_qid else None

            occs = [qid_map[q] for q in occ_qids if qid_map.get(q)]
            if occs:
                bio['occupations'] = occs

            positions = [qid_map[q] for q in position_qids if qid_map.get(q)]
            if positions:
                bio['positions'] = positions

            notable_works = [qid_map[q] for q in notable_wk_qids if qid_map.get(q)]
            if notable_works:
                bio['notable_works'] = notable_works

            parties = [qid_map[q] for q in party_qids if qid_map.get(q)]
            if parties:
                bio['parties'] = parties

            employers = [qid_map[q] for q in employer_qids if qid_map.get(q)]
            if employers:
                bio['employers'] = employers

            result = {k: v for k, v in bio.items() if v}
            self._wikidata_cache[wid] = result
            return result

        except Exception as exc:
            print(f"[WARN] Wikidata bio fetch failed for {wikidata_uri}: {exc}")
            self._wikidata_cache[wid] = {}
            return {}

    def _parse_bindings(self, bindings: List[Dict]) -> List[Dict]:
        return [{var: obj.get('value', '') for var, obj in b.items()} for b in bindings]

    def _hash(self, query: str) -> str:
        return hashlib.md5(query.encode()).hexdigest()

    def _cache_get(self, h: str) -> Optional[List[Dict]]:
        if h in self.cache:
            result, ts = self.cache[h]
            if time.time() - ts < self.cache_ttl:
                return result
            del self.cache[h]
        return None

    def _cache_set(self, h: str, result: List[Dict]):
        self.cache[h] = (result, time.time())


__all__ = ['VRTIKGRetriever']
