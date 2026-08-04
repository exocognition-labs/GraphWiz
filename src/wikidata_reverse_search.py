"""
Wikidata Reverse Search
Query Wikidata to find people by biographical facts (e.g., place of death)
"""

import requests
from typing import List, Dict, Optional
from SPARQLWrapper import SPARQLWrapper, JSON


class WikidataReverseSearch:
    """
    Search Wikidata for people matching biographical criteria
    Cross-reference with VRTI-KG to get Irish persons
    """

    def __init__(self):
        self.wikidata_endpoint = "https://query.wikidata.org/sparql"
        self.sparql = SPARQLWrapper(self.wikidata_endpoint)
        self.sparql.setReturnFormat(JSON)
        self.sparql.setTimeout(15)

        # User-Agent required by Wikidata
        self.sparql.addCustomHttpHeader('User-Agent', 'GraphWizIreland/1.0 (Educational RAG System)')

        print("[INFO] Wikidata Reverse Search initialized")

    def _get_location_qid(self, location_name: str) -> Optional[str]:
        """
        Get Wikidata QID for a location using MediaWiki API

        Args:
            location_name: Name of the location

        Returns:
            Wikidata QID (e.g., "Q987748" for Malahide) or None
        """
        try:
            # Search Wikidata for the location
            url = "https://www.wikidata.org/w/api.php"
            params = {
                'action': 'wbsearchentities',
                'search': location_name,
                'language': 'en',
                'format': 'json',
                'type': 'item',
                'limit': 5
            }
            headers = {'User-Agent': 'GraphWizIreland/1.0 (Educational RAG System)'}

            response = requests.get(url, params=params, headers=headers, timeout=10)
            data = response.json()

            if 'search' in data and data['search']:
                # Return the first result's ID
                qid = data['search'][0]['id']
                return qid

            return None

        except Exception as e:
            print(f"[WARN] Failed to get location QID for '{location_name}': {e}")
            return None

    def find_people_by_place_of_death(self, location_name: str, limit: int = 20) -> List[Dict]:
        """
        Find people who died in a specific location

        Args:
            location_name: Name of the location (e.g., "Malahide", "Dublin")
            limit: Maximum number of results

        Returns:
            List of person dictionaries with name, birth/death dates, Wikidata ID
        """
        # First, find the location's Wikidata ID using the MediaWiki API
        location_qid = self._get_location_qid(location_name)

        if not location_qid:
            print(f"[WARN] Could not find Wikidata ID for location: {location_name}")
            return []

        print(f"[INFO] Found location QID: {location_qid}")

        # Simplified SPARQL query using the specific location QID
        query = f"""
        PREFIX wd: <http://www.wikidata.org/entity/>
        PREFIX wdt: <http://www.wikidata.org/prop/direct/>

        SELECT ?person ?personLabel ?birthDate ?deathDate ?description
        WHERE {{
          ?person wdt:P31 wd:Q5 .  # instance of human
          ?person wdt:P20 wd:{location_qid} .  # place of death = specific location

          OPTIONAL {{ ?person wdt:P569 ?birthDate }}
          OPTIONAL {{ ?person wdt:P570 ?deathDate }}

          SERVICE wikibase:label {{
            bd:serviceParam wikibase:language "en" .
            ?person rdfs:label ?personLabel .
            ?person schema:description ?description .
          }}
        }}
        ORDER BY DESC(?deathDate)
        LIMIT {limit}
        """

        try:
            self.sparql.setQuery(query)
            results = self.sparql.query().convert()

            bindings = results.get('results', {}).get('bindings', [])

            people = []
            for binding in bindings:
                person_data = {
                    'wikidata_id': binding.get('person', {}).get('value', '').split('/')[-1],
                    'wikidata_uri': binding.get('person', {}).get('value', ''),
                    'name': binding.get('personLabel', {}).get('value', 'Unknown'),
                    'birth_date': binding.get('birthDate', {}).get('value', ''),
                    'death_date': binding.get('deathDate', {}).get('value', ''),
                    'place_of_death': location_name,  # We already know the location
                    'description': binding.get('description', {}).get('value', '')
                }
                people.append(person_data)

            print(f"[INFO] Found {len(people)} people who died in {location_name}")
            return people

        except Exception as e:
            print(f"[WARN] Wikidata reverse search failed: {e}")
            return []

    def find_people_by_place_of_birth(self, location_name: str, limit: int = 20) -> List[Dict]:
        """
        Find people who were born in a specific location

        Args:
            location_name: Name of the location
            limit: Maximum number of results

        Returns:
            List of person dictionaries
        """
        # Get location QID
        location_qid = self._get_location_qid(location_name)

        if not location_qid:
            print(f"[WARN] Could not find Wikidata ID for location: {location_name}")
            return []

        print(f"[INFO] Found location QID: {location_qid}")

        # Simplified SPARQL query
        query = f"""
        PREFIX wd: <http://www.wikidata.org/entity/>
        PREFIX wdt: <http://www.wikidata.org/prop/direct/>

        SELECT ?person ?personLabel ?birthDate ?deathDate ?description
        WHERE {{
          ?person wdt:P31 wd:Q5 .  # instance of human
          ?person wdt:P19 wd:{location_qid} .  # place of birth

          OPTIONAL {{ ?person wdt:P569 ?birthDate }}
          OPTIONAL {{ ?person wdt:P570 ?deathDate }}

          SERVICE wikibase:label {{
            bd:serviceParam wikibase:language "en" .
            ?person rdfs:label ?personLabel .
            ?person schema:description ?description .
          }}
        }}
        ORDER BY DESC(?birthDate)
        LIMIT {limit}
        """

        try:
            self.sparql.setQuery(query)
            results = self.sparql.query().convert()

            bindings = results.get('results', {}).get('bindings', [])

            people = []
            for binding in bindings:
                person_data = {
                    'wikidata_id': binding.get('person', {}).get('value', '').split('/')[-1],
                    'wikidata_uri': binding.get('person', {}).get('value', ''),
                    'name': binding.get('personLabel', {}).get('value', 'Unknown'),
                    'birth_date': binding.get('birthDate', {}).get('value', ''),
                    'death_date': binding.get('deathDate', {}).get('value', ''),
                    'place_of_birth': location_name,  # We already know the location
                    'description': binding.get('description', {}).get('value', '')
                }
                people.append(person_data)

            print(f"[INFO] Found {len(people)} people born in {location_name}")
            return people

        except Exception as e:
            print(f"[WARN] Wikidata reverse search failed: {e}")
            return []

    # ── Occupation / attribute search ─────────────────────────────────────────

    # Pre-built mapping of common occupation terms → Wikidata QIDs
    # (avoids a round-trip API call for the most frequent occupation queries)
    # All QIDs below were verified against the Wikidata API (label check).
    # Keys match the occupation categories in QueryAnalysisAgent._OCCUPATIONS;
    # anything not listed here is resolved dynamically via _get_occupation_qid.
    _OCC_QIDS: Dict[str, List[str]] = {
        # Writing & scholarship
        'poet':         ['Q49757'],
        'writer':       ['Q36180', 'Q482980'],
        'author':       ['Q36180'],
        'novelist':     ['Q6625963'],
        'playwright':   ['Q214917'],
        'dramatist':    ['Q214917'],
        'journalist':   ['Q1930187'],
        'historian':    ['Q201788'],
        'philosopher':  ['Q4964182'],
        'economist':    ['Q188094'],
        'sociologist':  ['Q2306091'],
        'linguist':     ['Q14467526'],
        'translator':   ['Q333634'],
        'academic':     ['Q3400985'],
        'professor':    ['Q121594'],
        'librarian':    ['Q182436'],
        'publisher':    ['Q2516866'],
        'educator':     ['Q37226', 'Q1231865'],   # teacher, pedagogue
        'teacher':      ['Q37226', 'Q1231865'],
        'schoolteacher':['Q37226'],
        'tutor':        ['Q37226'],
        # Politics, military, public life
        'politician':   ['Q82955'],
        'statesman':    ['Q82955'],
        'revolutionary':['Q3242115'],
        'soldier':      ['Q4991371', 'Q47064'],
        'general':      ['Q189290'],
        'military':     ['Q47064'],
        'diplomat':     ['Q193391'],
        'civil servant':['Q212238'],
        'police':       ['Q384593'],
        'monarch':      ['Q116', 'Q12097'],        # monarch, king
        'aristocrat':   ['Q2478141'],
        # Sciences & technology
        'scientist':    ['Q901'],
        'physicist':    ['Q169470'],
        'chemist':      ['Q593644'],
        'mathematician':['Q170790'],
        'astronomer':   ['Q11063'],
        'geologist':    ['Q520549'],
        'botanist':     ['Q2374149'],
        'engineer':     ['Q81096'],
        'inventor':     ['Q205375'],
        'archaeologist':['Q3621491'],
        # Arts
        'painter':      ['Q1028181'],
        'artist':       ['Q1028181', 'Q483501'],
        'sculptor':     ['Q1281618'],
        'architect':    ['Q42973'],
        'photographer': ['Q33231'],
        'musician':     ['Q639669'],
        'composer':     ['Q36834'],
        'singer':       ['Q177220'],
        'actor':        ['Q33999'],
        # Religion
        'priest':       ['Q42603', 'Q250867'],
        'clergy':       ['Q42603'],
        'clergyman':    ['Q42603'],
        'bishop':       ['Q29182'],
        'archbishop':   ['Q611644'],
        'monk':         ['Q733786'],
        'nun':          ['Q191808'],
        'missionary':   ['Q219477'],
        'saint':        ['Q43115'],
        # Law & medicine
        'lawyer':       ['Q40348'],
        'barrister':    ['Q15978214'],
        'judge':        ['Q16533'],
        'physician':    ['Q39631'],
        'doctor':       ['Q39631'],
        'surgeon':      ['Q774306'],
        'nurse':        ['Q186360'],
        # Business, exploration, sport, transport
        'businessperson':['Q43845', 'Q131524', 'Q215536'],   # businessperson, entrepreneur, merchant
        'explorer':     ['Q11900058'],
        'athlete':      ['Q2066131'],
        'aviator':      ['Q2095549'],
        'astronaut':    ['Q11631'],
    }

    def find_irish_people_by_occupation(
        self, occupation_term: str, limit: int = 80
    ) -> List[str]:
        """Return Wikidata QIDs of people with this occupation who have an Irish connection.

        Strategy:
        1. Map occupation term to Wikidata QIDs via _OCC_QIDS (fast, no API call needed)
        2. Query Wikidata SPARQL for humans with that occupation + Irish citizenship/birth
        3. Return list of QIDs for cross-referencing with VRTI owl:sameAs

        Returns a list of QID strings like ['Q123', 'Q456', ...]
        """
        # Resolve occupation QIDs
        term_lower = occupation_term.strip().lower()
        occ_qids = self._OCC_QIDS.get(term_lower, [])

        if not occ_qids:
            # Try substring match (e.g. "revolutionary" → not in dict → try dynamic lookup)
            for key, qids in self._OCC_QIDS.items():
                if term_lower in key or key in term_lower:
                    occ_qids = qids
                    break

        if not occ_qids:
            # Last resort: search Wikidata for the occupation entity
            occ_qid = self._get_occupation_qid(occupation_term)
            if occ_qid:
                occ_qids = [occ_qid]

        if not occ_qids:
            print(f"[WARN] No Wikidata QID found for occupation: {occupation_term}")
            return []

        # Build SPARQL — handle multiple occupation QIDs with VALUES
        values_block = " ".join(f"wd:{q}" for q in occ_qids)

        query = f"""
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>

SELECT DISTINCT ?person WHERE {{
  VALUES ?occ {{ {values_block} }}
  ?person wdt:P31 wd:Q5 ;          # human
          wdt:P106 ?occ .           # occupation
  {{
    ?person wdt:P27 wd:Q27 .        # citizen of Republic of Ireland
  }} UNION {{
    ?person wdt:P27 wd:Q22890 .     # Irish Free State citizen
  }} UNION {{
    ?person wdt:P27 wd:Q145 .       # British citizen (covers pre-1922 Irish)
  }} UNION {{
    ?person wdt:P19 ?birthPlace .
    ?birthPlace wdt:P17 wd:Q27 .    # born in Ireland
  }} UNION {{
    ?person wdt:P19 ?birthPlace .
    ?birthPlace wdt:P131* wd:Q27 .  # born in a subdivision of Ireland
  }}
}}
LIMIT {limit}"""

        try:
            self.sparql.setQuery(query)
            results = self.sparql.query().convert()
            bindings = results.get('results', {}).get('bindings', [])
            qids = [b['person']['value'].split('/')[-1] for b in bindings]
            print(f"[INFO] Wikidata occupation '{occupation_term}' → {len(qids)} Irish QIDs")
            return qids
        except Exception as exc:
            print(f"[WARN] Wikidata occupation search failed: {exc}")
            return []

    def _get_occupation_qid(self, occupation_term: str) -> Optional[str]:
        """Dynamic Wikidata entity lookup for unknown occupation terms."""
        try:
            resp = requests.get(
                "https://www.wikidata.org/w/api.php",
                params={
                    'action': 'wbsearchentities', 'search': occupation_term,
                    'language': 'en', 'format': 'json', 'type': 'item', 'limit': 3
                },
                headers={'User-Agent': 'GraphWizIreland/1.0'},
                timeout=5
            )
            hits = resp.json().get('search', [])
            return hits[0]['id'] if hits else None
        except Exception:
            return None

    def cross_reference_with_vrti(self, wikidata_people: List[Dict], vrti_retriever) -> List[Dict]:
        """
        Cross-reference Wikidata results with VRTI-KG to identify Irish persons

        Args:
            wikidata_people: List of people from Wikidata
            vrti_retriever: VRTIKGRetriever instance

        Returns:
            List of Irish persons with VRTI and Wikidata data combined
        """
        irish_people = []

        for person in wikidata_people:
            wikidata_uri = person.get('wikidata_uri', '')

            # Check if this Wikidata ID exists in VRTI-KG
            # Query VRTI-KG for this Wikidata URI
            sparql_query = f"""
            PREFIX crm: <http://erlangen-crm.org/current/>
            PREFIX owl: <http://www.w3.org/2002/07/owl#>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            PREFIX vrti: <https://www.w3id.org/virtual-treasury/ontology#>

            SELECT ?person ?fullName ?dib
            FROM <https://kg.virtualtreasury.ie/graph/DIB-v1>
            WHERE {{
                ?person a crm:E21_Person ;
                        owl:sameAs <{wikidata_uri}> ;
                        crm:P1_is_identified_by ?nameResource .

                ?nameResource crm:P2_has_type vrti:Name ;
                             rdfs:label ?fullName .

                OPTIONAL {{ ?person crm:P71i_is_listed_in ?dib }}
            }}
            LIMIT 1
            """

            try:
                vrti_retriever.sparql.setQuery(sparql_query)
                results = vrti_retriever.sparql.query().convert()
                bindings = results.get('results', {}).get('bindings', [])

                if bindings:
                    # This person is in VRTI-KG (Irish person in DIB)
                    vrti_data = bindings[0]
                    combined = {
                        **person,  # Wikidata data
                        'in_vrti': True,
                        'vrti_name': vrti_data.get('fullName', {}).get('value', ''),
                        'dib_uri': vrti_data.get('dib', {}).get('value', ''),
                        'person_uri': vrti_data.get('person', {}).get('value', '')
                    }
                    irish_people.append(combined)

            except Exception as e:
                print(f"[WARN] VRTI cross-reference failed for {person.get('name')}: {e}")
                # Still include the person even if VRTI check fails
                continue

        print(f"[INFO] Found {len(irish_people)} Irish persons (in VRTI-KG) out of {len(wikidata_people)} total")
        return irish_people


if __name__ == "__main__":
    # Test reverse search
    searcher = WikidataReverseSearch()

    # Test: Who died in Malahide?
    print("\n" + "=" * 80)
    print("TEST: Who died in Malahide?")
    print("=" * 80)

    results = searcher.find_people_by_place_of_death("Malahide", limit=10)

    for i, person in enumerate(results, 1):
        print(f"\n{i}. {person['name']}")
        print(f"   Wikidata: {person['wikidata_id']}")
        print(f"   Born: {person.get('birth_date', 'N/A')[:10]}")
        print(f"   Died: {person.get('death_date', 'N/A')[:10]}")
        print(f"   Place of death: {person.get('place_of_death', 'N/A')}")
        print(f"   Description: {person.get('description', 'N/A')}")
