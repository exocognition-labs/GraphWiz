"""
GraphWiz Ireland — v9.0 Premium UI
"""

import streamlit as st
import os, html as _html, json
import streamlit.components.v1 as components
from pathlib import Path
import hashlib


from rag_engine import IrelandRAGEngine
from dataset_loader import ensure_dataset_files
from vrti_schema import CENTURY_COUNTS, PLACES_COUNT

env_file = Path(__file__).parent.parent / '.env'
if env_file.exists():
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ[k.strip()] = v.strip()

# ── Helpers ───────────────────────────────────────────────────────────────────
def _parse_wkt(wkt: str):
    """Parse a GeoSPARQL WKT POINT literal → (lat, lon) or None."""
    try:
        inner = wkt.strip().split('POINT')[-1].strip('() \n\r')
        parts = inner.split()
        return float(parts[1]), float(parts[0])   # WKT is lon lat → return lat, lon
    except Exception:
        return None


def _render_leaflet_map(markers: list, height: int = 340):
    """Render a Leaflet.js map with birth (green) / death (red) pins via st.components."""
    markers_json = json.dumps(markers)
    map_html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    body {{ margin:0; padding:0; background:transparent; }}
    #map {{ width:100%; height:{height}px; border-radius:12px; overflow:hidden; }}
    .legend {{ background:#1a211d; color:#e2ebe4; padding:6px 10px;
               border-radius:8px; font:12px/1.5 Inter,sans-serif;
               border:1px solid rgba(55,78,65,0.55); }}
  </style>
</head>
<body>
<div id="map"></div>
<script>
(function(){{
  var map = L.map('map', {{zoomControl:true}}).setView([53.4, -8.0], 6);
  L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
      attribution: '&copy; OpenStreetMap &amp; CartoDB',
      subdomains: 'abcd', maxZoom: 19
  }}).addTo(map);

  var markers = {markers_json};

  function makeIcon(color) {{
    return L.divIcon({{
      html: '<div style="width:14px;height:14px;background:' + color +
            ';border-radius:50%;border:2.5px solid #fff;box-shadow:0 2px 6px rgba(0,0,0,0.5)"></div>',
      iconSize: [14,14], iconAnchor:[7,7], className:''
    }});
  }}

  var bounds = [];
  var hasPlace = false;
  markers.forEach(function(m) {{
    var color, label;
    if (m.type === 'birth')      {{ color = '#3d7a59'; label = '🟢 Born here'; }}
    else if (m.type === 'death') {{ color = '#c9a227'; label = '🟡 Died here'; }}
    else                         {{ color = '#4a90d9'; label = '📍 Location'; hasPlace = true; }}
    L.marker([m.lat, m.lon], {{icon: makeIcon(color)}})
     .addTo(map)
     .bindPopup('<div style="font:13px Inter,sans-serif">'
                + '<b>' + m.name + '</b><br>' + label + '</div>');
    bounds.push([m.lat, m.lon]);
  }});

  if (bounds.length > 1) {{
    map.fitBounds(bounds, {{padding:[30,30]}});
  }} else if (bounds.length === 1) {{
    map.setView(bounds[0], 11);
  }}

  // Legend — only show the marker types actually present
  var legend = L.control({{position:'bottomright'}});
  legend.onAdd = function() {{
    var d = L.DomUtil.create('div','legend');
    if (hasPlace) {{
      d.innerHTML = '<span style="color:#4a90d9">●</span> Location';
    }} else {{
      d.innerHTML = '<span style="color:#3d7a59">●</span> Birth &nbsp; '
                  + '<span style="color:#c9a227">●</span> Death';
    }}
    return d;
  }};
  legend.addTo(map);
}})();
</script>
</body>
</html>"""
    components.html(map_html, height=height + 6, scrolling=False)


def _portrait_url(url: str) -> str:
    """Normalise a Wikimedia Commons URL to a directly-embeddable image URL.

    Handles the formats that come back from VRTI / Wikidata:
      • https://commons.wikimedia.org/wiki/File:Name.jpg  → page, not image
      • https://commons.wikimedia.org/wiki/Special:FilePath/Name.jpg → image ✓
      • https://upload.wikimedia.org/...  → direct CDN image ✓

    CRITICAL: filenames must be percent-encoded. Irish names are full of
    apostrophes (O'Connell, O'Brien…), spaces and parentheses — unencoded
    they silently break the URL/HTML attribute and the image never renders.
    A ?width=400 thumbnail parameter keeps downloads small and fast.
    """
    from urllib.parse import quote, unquote

    if not url or not url.startswith('http'):
        return ''
    if url.startswith('http://'):
        url = 'https://' + url[7:]

    filename = ''
    if '/wiki/File:' in url:
        filename = url.split('/wiki/File:')[-1]
    elif '/wiki/Special:FilePath/' in url:
        filename = url.split('/wiki/Special:FilePath/')[-1].split('?')[0]

    if filename:
        # decode first so already-encoded names aren't double-encoded
        filename = unquote(filename).replace(' ', '_')
        safe = quote(filename, safe='')
        return (f'https://commons.wikimedia.org/wiki/Special:FilePath/{safe}'
                f'?width=400')
    return url


def _render_portrait(url: str, caption: str = '', credit: bool = True):
    """Render a portrait as a browser-loaded <img>.

    We embed the (already percent-encoded) Commons URL directly so the user's
    browser fetches it. This deliberately avoids st.image, whose `width=` API
    differs across Streamlit versions — on the deployed Streamlit 1.36,
    `width="stretch"` raises a StreamlitAPIException (not a TypeError), so the
    old fallback was skipped and the image silently never rendered. Loading the
    image client-side also sidesteps any server-side fetch that Wikimedia
    rate-limits on the shared Space IP. The filename is percent-encoded by
    _portrait_url, so the URL is safe inside the src attribute even for Irish
    names full of apostrophes and spaces.
    """
    import html as _html
    img = _portrait_url(url)
    if not img:
        return
    cap = _html.escape(caption or '')
    cap_html = (
        f"<div style=\"font-size:0.72rem;text-align:center;color:{TXT};"
        f"margin-top:0.35rem;line-height:1.3\">{cap}</div>"
    ) if cap else ""
    credit_html = (
        f"<div style=\"font-size:0.65rem;text-align:center;color:{MUTED};"
        f"margin-top:0.1rem\">📷 Wikimedia Commons</div>"
    ) if credit else ""
    try:
        st.markdown(
            f"<img src=\"{img}\" alt=\"{cap}\" loading=\"lazy\" "
            f"style=\"width:100%;border-radius:8px;display:block;"
            f"border:1px solid {BORDER}\"/>"
            f"{cap_html}{credit_html}",
            unsafe_allow_html=True,
        )
    except Exception:
        pass   # never let a broken image kill the answer render


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GraphWiz Ireland",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Session state ─────────────────────────────────────────────────────────────
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'settings' not in st.session_state:
    st.session_state.settings = {
        'top_k': 5, 'semantic_weight': 0.7,
        'use_vrti_kg': True, 'use_wikipedia': True
    }
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False   # default to light mode

DM = st.session_state.dark_mode

# ── Design tokens — Scholarly Edition (Celtic Gold × Forest Green) ────────────
if DM:
    BG      = "#0c100e"
    SURFACE = "#131916"
    CARD    = "#1a211d"
    BORDER  = "rgba(55,78,65,0.55)"
    TXT     = "#e2ebe4"
    MUTED   = "#718c7a"
    ACCENT  = "#c9a227"          # Celtic gold
    ACCENT2 = "#3d7a59"          # forest green
    SHADOW  = "0 2px 10px rgba(0,0,0,0.55)"
    SHADOW2 = "0 8px 30px rgba(0,0,0,0.70)"
    INPUT_SHADOW = "0 0 0 1.5px rgba(55,78,65,0.6)"
else:
    BG      = "#faf8f4"          # warm parchment
    SURFACE = "#ffffff"
    CARD    = "#f3efe8"          # warm card
    BORDER  = "#ddd6c8"
    TXT     = "#1c1a14"
    MUTED   = "#8a7c68"
    ACCENT  = "#9a7112"          # dark amber/gold
    ACCENT2 = "#2d6a4f"          # forest green
    SHADOW  = "0 1px 5px rgba(0,0,0,0.06), 0 2px 4px rgba(0,0,0,0.04)"
    SHADOW2 = "0 6px 20px rgba(0,0,0,0.09)"
    INPUT_SHADOW = "0 0 0 1.5px #ddd6c8"

# Derived tokens
CARD_HOVER_BORDER = "rgba(201,162,39,0.5)"  if DM else "rgba(154,113,18,0.4)"
MSG_USER_BG       = "rgba(201,162,39,0.07)" if DM else "rgba(154,113,18,0.06)"
MSG_USER_BORDER   = "rgba(201,162,39,0.18)" if DM else "rgba(154,113,18,0.14)"
FOCUS_RING        = "rgba(201,162,39,0.22)" if DM else "rgba(154,113,18,0.16)"
GOLD_TINT         = "rgba(201,162,39,0.08)" if DM else "rgba(154,113,18,0.06)"

# ── CSS ───────────────────────────────────────────────────────────────────────
_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,400;0,600;0,700;1,400&display=swap');

/* ═══════════════════════════════════════════════════
   GRAPHWIZ IRELAND — SCHOLARLY EDITION v11.0
   Celtic Gold · Forest Green · Editorial
   ═══════════════════════════════════════════════════ */

/* ── Reset & Base ──────────────────────────────── */
*, *::before, *::after {{
    font-family: 'Inter', -apple-system, sans-serif !important;
    box-sizing: border-box;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}}

/* ── Material Icons — must NOT inherit Inter override ── */
[data-testid="stIconMaterial"] {{
    font-family: 'Material Symbols Rounded', 'Material Icons', 'Material Icons Outlined' !important;
    font-feature-settings: 'liga' 1 !important;
    -webkit-font-feature-settings: 'liga' 1 !important;
    font-size: 20px !important;
    line-height: 1 !important;
    font-style: normal !important;
    font-weight: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    display: inline-block !important;
}}

/* ── Animations ─────────────────────────────────── */
@keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes fadeIn {{
    from {{ opacity: 0; }}
    to   {{ opacity: 1; }}
}}

/* ── Override Streamlit base CSS variables ─────── */
:root {{
    --background-color: {BG} !important;
    --secondary-background-color: {CARD} !important;
    --text-color: {TXT} !important;
    --primary-color: {ACCENT} !important;
    --font: 'Inter', -apple-system, sans-serif !important;
}}

/* ── Global background ─────────────────────────── */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main, section.main,
.block-container {{
    background: {BG} !important;
    background-color: {BG} !important;
    color: {TXT} !important;
}}

/* ── Kill Streamlit's rerun spinner widget ────────── */
[data-testid="stStatusWidget"] {{
    display: none !important;
}}
/* ── Chat-style overlay while first query loads ──────
   Sits above the stale welcome DOM and shows the real
   chat UI (user bubble + thinking animation).          */
#gw-chat-overlay {{
    position: fixed !important;
    inset: 0 !important;
    background: {BG} !important;
    z-index: 999999 !important;
    overflow-y: auto !important;
    padding: 1.5rem 2.5rem 8rem !important;
}}

/* ── Header — shrink to zero, overflow visible so toggle can peek out ── */
[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}}
[data-testid="stDecoration"],
footer, .stDeployButton {{
    display: none !important;
}}

/* ── Hide the Deploy / status section of the toolbar ── */
[data-testid="stToolbar"] > div > div:last-child {{
    display: none !important;
}}

/* ── Sidebar toggle button — pin top-left ── */
[data-testid="stToolbar"] > div > div:first-child {{
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    position: fixed !important;
    top: 0.5rem !important;
    left: 0.3rem !important;
    z-index: 999999 !important;
    background: {CARD} !important;
    border-radius: 0 8px 8px 0 !important;
    box-shadow: 2px 2px 8px rgba(0,0,0,0.5) !important;
    padding: 0.2rem 0.3rem !important;
    cursor: pointer !important;
}}

/* ── Hide arrow SVGs on BOTH sidebar toggle buttons ──
   open state  = stSidebarCollapseButton
   closed state = collapsedControl  (Streamlit's collapsed-sidebar control) */
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {{
    display: none !important;
}}

/* ── Show the same hamburger ☰ in both states ── */
[data-testid="stSidebarCollapseButton"] button::before,
[data-testid="collapsedControl"] button::before {{
    content: "☰" !important;
    font-size: 1.25rem !important;
    line-height: 1 !important;
    color: {TXT} !important;
    font-family: sans-serif !important;
    display: inline-block !important;
}}

/* ── Keep the closed-state hamburger ALWAYS visible (not only on hover) ── */
[data-testid="collapsedControl"] {{
    opacity: 1 !important;
    visibility: visible !important;
    transform: none !important;
    pointer-events: auto !important;
    z-index: 999999 !important;
}}
[data-testid="collapsedControl"] button {{
    opacity: 1 !important;
    visibility: visible !important;
}}

/* (The top-right Home button is created and styled entirely in JS —
   see ensureHomeButton() in the components.html block.) */

/* ── Bottom input area ──────────────────────────── */
html body section[data-testid="stBottom"],
html body div[data-testid="stBottom"],
html body [data-testid="stBottom"] {{
    background: {BG} !important;
    background-color: {BG} !important;
    border-top: 1px solid {BORDER} !important;
    box-shadow: none !important;
    padding: 0.5rem 0 0.75rem !important;
    backdrop-filter: blur(20px) !important;
}}

html body [data-testid="stBottom"] > *:not([data-testid="stChatInput"]) {{
    background: transparent !important;
    background-color: transparent !important;
}}

/* ── Main content ──────────────────────────────── */
.main .block-container {{
    padding: 1.5rem 2.5rem 8rem !important;
    max-width: 860px !important;
    margin: 0 auto !important;
}}

/* ── Sidebar ───────────────────────────────────── */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {{
    background: {SURFACE} !important;
    background-color: {SURFACE} !important;
    border-right: 1px solid {BORDER} !important;
}}

[data-testid="stSidebar"] * {{
    color: {TXT} !important;
}}

[data-testid="stSidebar"] > div:first-child {{
    padding: 0.875rem 1rem 1.5rem !important;
    margin-top: 0 !important;
}}

[data-testid="stSidebarContent"],
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]:first-child {{
    margin-top: 0 !important;
    padding-top: 0 !important;
}}

/* ── Buttons — sidebar ───────────────────────────── */
[data-testid="stSidebar"] .stButton > button {{
    background: {CARD} !important;
    color: {TXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 7px !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    height: 38px !important;
    min-height: 38px !important;
    max-height: 38px !important;
    width: 100% !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    cursor: pointer !important;
    transition: border-color 0.15s, color 0.15s, background 0.15s !important;
    box-shadow: none !important;
}}

[data-testid="stSidebar"] .stButton > button:hover {{
    border-color: {CARD_HOVER_BORDER} !important;
    color: {ACCENT} !important;
    background: {BG} !important;
}}

/* ── Buttons — main area (editorial card style) ─── */
.main .block-container .stButton > button,
section.main .block-container .stButton > button,
[data-testid="stMain"] .stButton > button,
[data-testid="stAppViewBlockContainer"] .stButton > button,
[data-testid="stVerticalBlock"] .stButton > button {{
    background: {CARD} !important;
    color: {TXT} !important;
    border: 1px solid {BORDER} !important;
    border-left: 3px solid {ACCENT} !important;
    border-radius: 6px !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em !important;
    height: auto !important;
    min-height: 56px !important;
    max-height: none !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    white-space: normal !important;
    line-height: 1.4 !important;
    padding: 0.75rem 1rem !important;
    cursor: pointer !important;
    transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease !important;
    box-shadow: {SHADOW} !important;
}}

.main .block-container .stButton > button:hover,
[data-testid="stMain"] .stButton > button:hover,
[data-testid="stAppViewBlockContainer"] .stButton > button:hover,
[data-testid="stVerticalBlock"] .stButton > button:hover {{
    border-color: {CARD_HOVER_BORDER} !important;
    border-left-color: {ACCENT} !important;
    color: {ACCENT} !important;
    background: {"rgba(26,33,29,0.95)" if DM else "#f8f5ef"} !important;
    box-shadow: {SHADOW2} !important;
}}

.main .block-container .stButton > button:active,
[data-testid="stMain"] .stButton > button:active {{
    transform: scale(0.99) !important;
}}

/* ── Keep content crisp while a query is running ──
   Streamlit dims/blurs the page (data-teststate="running") during processing,
   which made the first search show a faded/blurry background behind the search
   animation. Force full opacity so only the (still-animating) search dots and
   text are seen — clear, not blurry. */
.stApp[data-teststate="running"] {{ opacity: 1 !important; }}
[data-teststate="running"] [data-testid="stMain"],
[data-teststate="running"] section[data-testid="stMain"],
[data-teststate="running"] .block-container,
[data-teststate="running"] [data-testid="stChatMessage"] {{
    opacity: 1 !important;
    filter: none !important;
}}

/* ── Chat messages ────────────────────────────── */
[data-testid="stChatMessage"] {{
    background: transparent !important;
    border: none !important;
    padding: 0.625rem 0 !important;
    gap: 0.75rem !important;
    /* No entrance fade: the search animation (dots + cycling text) should
       appear instantly and crisply rather than fading in. */
    animation: none !important;
}}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
[data-testid="stChatMessageContent"] {{
    max-width: 90% !important;
}}

/* Avatars */
[data-testid="chatAvatarIcon-user"],
[data-testid="chatAvatarIcon-assistant"] {{
    background: {CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 50% !important;
    width: 34px !important;
    height: 34px !important;
    min-width: 34px !important;
    flex-shrink: 0 !important;
    align-self: flex-start !important;
}}

[data-testid="chatAvatarIcon-assistant"] {{
    background: {GOLD_TINT} !important;
    border-color: {ACCENT} !important;
}}

/* Icon inside assistant avatar — use accent colour so it's visible */
[data-testid="chatAvatarIcon-assistant"] svg,
[data-testid="chatAvatarIcon-assistant"] img,
[data-testid="chatAvatarIcon-assistant"] [data-testid="stIconMaterial"] {{
    color: {ACCENT} !important;
    fill: {ACCENT} !important;
}}

/* Message text */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] td {{
    color: {TXT} !important;
    font-size: 0.9375rem !important;
    line-height: 1.75 !important;
}}

/* ── Chat input ────────────────────────────────── */
[data-testid="stChatInput"] {{
    background: {SURFACE} !important;
    background-color: {SURFACE} !important;
    border: 1.5px solid {BORDER} !important;
    border-radius: 10px !important;
    box-shadow: {INPUT_SHADOW} !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}}

[data-testid="stChatInput"]:focus-within {{
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 3px {FOCUS_RING} !important;
}}

[data-testid="stChatInput"] textarea {{
    background: {SURFACE} !important;
    color: {TXT} !important;
    -webkit-text-fill-color: {TXT} !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    font-size: 0.9375rem !important;
    line-height: 1.55 !important;
    padding: 0.65rem 1rem !important;
    min-height: 44px !important;
    max-height: 120px !important;
    resize: none !important;
    overflow-y: auto !important;
}}

[data-testid="stChatInput"] textarea::placeholder {{
    color: {MUTED} !important;
    /* Reset webkit fill so JS inline -webkit-text-fill-color on the textarea
       doesn't bleed through and make the placeholder invisible */
    -webkit-text-fill-color: {MUTED} !important;
    opacity: 1 !important;
}}

[data-testid="stChatInput"] button,
[data-testid="stChatInput"] [data-testid="baseButton-primaryFormSubmit"] {{
    background: {ACCENT} !important;
    border: none !important;
    border-radius: 7px !important;
    width: 36px !important;
    height: 36px !important;
    min-width: 36px !important;
    margin: 8px !important;
    padding: 0 !important;
    color: {"#0c100e" if DM else "#1c1a14"} !important;
    transition: all 0.15s ease !important;
    flex-shrink: 0 !important;
}}

[data-testid="stChatInput"] button:hover {{
    opacity: 0.85 !important;
    transform: scale(1.06) !important;
}}

/* ── Sidebar stat pills (replaces st.metric) ────── */
.stat-row {{
    display: flex;
    gap: 0.5rem;
    margin: 0.5rem 0 1rem;
    flex-wrap: wrap;
}}
.stat-pill {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 0.35rem 0.625rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.1rem;
    flex: 1;
    min-width: 52px;
    text-align: center;
    position: relative;
    cursor: default;
    transition: border-color 0.15s;
}}
.stat-pill:hover {{
    border-color: {CARD_HOVER_BORDER};
}}
/* Tooltip bubble */
.stat-pill[data-tip]::after {{
    content: attr(data-tip);
    position: absolute;
    top: calc(100% + 6px);
    left: 50%;
    transform: translateX(-50%);
    background: {SURFACE};
    color: {TXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 0.45rem 0.65rem;
    font-size: 0.7rem;
    font-weight: 400;
    line-height: 1.45;
    white-space: normal;
    width: 200px;
    text-align: left;
    box-shadow: {SHADOW2};
    z-index: 9999;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.15s ease;
}}
.stat-pill[data-tip]:hover::after {{
    opacity: 1;
}}
.stat-label {{
    font-size: 0.55rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: {MUTED};
}}
.stat-value {{
    font-size: 0.9375rem;
    font-weight: 700;
    color: {TXT};
    line-height: 1.1;
}}
.stat-value.accent {{ color: {ACCENT}; }}

/* ── Sliders ────────────────────────────────────── */
/* Thumb */
[data-testid="stSlider"] [role="slider"] {{
    background: {ACCENT} !important;
    border-color: {ACCENT} !important;
    box-shadow: 0 0 0 4px {GOLD_TINT} !important;
}}
/* Filled track — BaseUI renders this as the first child div of the track container */
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {{
    background: {ACCENT} !important;
}}
/* Label */
[data-testid="stSlider"] label,
.stSlider label {{
    color: {TXT} !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.005em !important;
}}
/* Track background */
[data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
    background: {BORDER} !important;
}}

/* ── Checkboxes ─────────────────────────────────── */
/* Box - unchecked */
[data-baseweb="checkbox"] [role="checkbox"] {{
    border-color: {BORDER} !important;
    border-radius: 4px !important;
    background-color: transparent !important;
    transition: background-color 0.15s, border-color 0.15s !important;
}}
/* Box - checked */
[data-baseweb="checkbox"] [role="checkbox"][aria-checked="true"] {{
    background-color: {ACCENT} !important;
    border-color: {ACCENT} !important;
}}
/* Checkmark SVG */
[data-baseweb="checkbox"] [role="checkbox"][aria-checked="true"] svg path {{
    fill: {"#0c100e" if DM else "#ffffff"} !important;
}}
/* Label text */
.stCheckbox label,
[data-testid="stCheckbox"] label {{
    color: {TXT} !important;
    font-size: 0.875rem !important;
    font-weight: 400 !important;
    gap: 0.5rem !important;
}}

/* ── Expanders — full selector coverage ─────────── */
/* Container: always visible border */
[data-testid="stExpander"] {{
    border: 1px solid {BORDER} !important;
    border-radius: 12px !important;
    background: {CARD} !important;
    box-shadow: {SHADOW} !important;
    overflow: hidden !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    margin-bottom: 0 !important;
}}
[data-testid="stExpander"]:hover {{
    border-color: {CARD_HOVER_BORDER} !important;
    box-shadow: 0 0 0 3px {FOCUS_RING} !important;
}}
[data-testid="stExpander"][open] {{
    border-color: {ACCENT} !important;
}}
/* Header — details/summary pattern (Streamlit 1.28+) */
[data-testid="stExpander"] > details > summary,
[data-testid="stExpander"] > summary,
.streamlit-expanderHeader {{
    background: {CARD} !important;
    color: {TXT} !important;
    font-weight: 500 !important;
    font-size: 0.8125rem !important;
    padding: 0.65rem 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    cursor: pointer !important;
    list-style: none !important;
    -webkit-appearance: none !important;
    transition: color 0.15s !important;
}}
[data-testid="stExpander"][open] > details > summary,
[data-testid="stExpander"][open] > summary {{
    border-radius: 12px 12px 0 0 !important;
    border-bottom: 1px solid {BORDER} !important;
}}
[data-testid="stExpander"] summary:hover,
.streamlit-expanderHeader:hover {{
    color: {ACCENT} !important;
}}
/* Content — scrollable panel */
[data-testid="stExpanderDetails"],
[data-testid="stExpander"] > details > div,
.streamlit-expanderContent {{
    background: {CARD} !important;
    padding: 0.875rem 1rem !important;
    max-height: 420px !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    scrollbar-width: thin !important;
    scrollbar-color: {BORDER} transparent !important;
    border-top: 1px solid {BORDER} !important;
    border-radius: 0 0 12px 12px !important;
}}
[data-testid="stExpanderDetails"] *,
.streamlit-expanderContent * {{ color: {TXT} !important; }}
/* Custom webkit scrollbar inside expanders */
[data-testid="stExpanderDetails"]::-webkit-scrollbar,
.streamlit-expanderContent::-webkit-scrollbar {{
    width: 5px !important;
}}
[data-testid="stExpanderDetails"]::-webkit-scrollbar-track,
.streamlit-expanderContent::-webkit-scrollbar-track {{
    background: transparent !important;
}}
[data-testid="stExpanderDetails"]::-webkit-scrollbar-thumb,
.streamlit-expanderContent::-webkit-scrollbar-thumb {{
    background: {BORDER} !important;
    border-radius: 5px !important;
}}
[data-testid="stExpanderDetails"]::-webkit-scrollbar-thumb:hover,
.streamlit-expanderContent::-webkit-scrollbar-thumb:hover {{
    background: {MUTED} !important;
}}

/* ── Sidebar section labels ─────────────────────── */
.sb-label {{
    font-size: 0.6rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: {MUTED};
    margin: 0.875rem 0 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}}
.sb-label::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: {BORDER};
}}

/* ── Dividers ───────────────────────────────────── */
hr {{
    border: none !important;
    border-top: 1px solid {BORDER} !important;
    margin: 1rem 0 !important;
}}

/* ── Captions ───────────────────────────────────── */
.stCaption, [data-testid="stCaptionContainer"] p {{
    color: {MUTED} !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.01em !important;
}}

/* ── Code blocks ────────────────────────────────── */
pre, .stCode {{
    background: {CARD if DM else "#ece8df"} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 7px !important;
    font-size: 0.8125rem !important;
}}

/* ── Alerts ─────────────────────────────────────── */
.stAlert > div {{
    background: {CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 12px !important;
    color: {TXT} !important;
}}

/* ── Text areas ─────────────────────────────────── */
.stTextArea textarea {{
    background: {SURFACE if DM else "#f5f2eb"} !important;
    color: {TXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 7px !important;
    font-size: 0.8125rem !important;
}}

/* ── Source cards ───────────────────────────────── */
.src-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 0.4rem 0;
    box-shadow: {SHADOW};
    transition: border-color 0.2s, box-shadow 0.2s, transform 0.2s;
}}

.src-card:hover {{
    border-color: {CARD_HOVER_BORDER};
    box-shadow: {SHADOW2};
    transform: translateX(2px);
}}

.src-badge {{
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 6px;
    font-size: 0.6rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-right: 0.35rem;
    vertical-align: middle;
}}

.bdg-wiki  {{ background: {ACCENT2}; color: #fff; }}
.bdg-dib   {{ background: {ACCENT}; color: {"#0c100e" if DM else "#1c1a14"}; }}
.bdg-vrti  {{ background: {ACCENT}; color: {"#0c100e" if DM else "#1c1a14"}; }}

/* ── (suggestion cards handled via main button style above) ── */

/* ── Thinking / searching animation ─────────────── */
@keyframes gwDot {{
    0%, 60%, 100% {{ transform: translateY(0);    opacity: 0.3; }}
    30%           {{ transform: translateY(-6px); opacity: 1;   }}
}}
@keyframes gwTextIn {{
    0%,  2% {{ opacity: 0; transform: translateY(5px);  }}
    8%, 21% {{ opacity: 1; transform: translateY(0);    }}
    27%,100% {{ opacity: 0; transform: translateY(-5px); }}
}}
.gw-dot {{
    width: 7px; height: 7px;
    border-radius: 50%;
    background: {ACCENT};
    display: inline-block;
    animation: gwDot 1.4s ease-in-out infinite;
}}
.gw-thinking-texts {{
    position: relative;
    height: 1.25em;
    overflow: hidden;
}}
.gw-thinking-texts span {{
    position: absolute;
    left: 0;
    opacity: 0;
    font-size: 0.8rem;
    color: {MUTED};
    white-space: nowrap;
    animation: gwTextIn 12s ease-in-out infinite;
}}
.gw-thinking-texts .gw-t1 {{ animation-delay: 0s;  }}
.gw-thinking-texts .gw-t2 {{ animation-delay: 3s;  }}
.gw-thinking-texts .gw-t3 {{ animation-delay: 6s;  }}
.gw-thinking-texts .gw-t4 {{ animation-delay: 9s;  }}

/* ── Scrollbar ──────────────────────────────────── */
::-webkit-scrollbar {{ width: 4px; height: 4px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{
    background: {BORDER};
    border-radius: 4px;
}}
::-webkit-scrollbar-thumb:hover {{
    background: {MUTED};
}}

/* ── Responsive ─────────────────────────────────── */
@media (max-width: 900px) {{
    .main .block-container {{
        padding: 1rem 1.25rem 7.5rem !important;
        max-width: 100% !important;
    }}
}}
@media (max-width: 600px) {{
    .main .block-container {{
        padding: 0.75rem 0.875rem 7rem !important;
    }}
    [data-testid="stSidebar"] {{
        min-width: 240px !important;
    }}
}}

/* ── Mobile chat input fixes ──────────────────────── */
@media (max-width: 768px) {{
    /* Ensure bottom bar background is correct */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottom"] > div > div {{
        background: {BG} !important;
        background-color: {BG} !important;
    }}
    /* Input box */
    [data-testid="stChatInput"] {{
        background: {SURFACE} !important;
        background-color: {SURFACE} !important;
        border-color: {BORDER} !important;
    }}
    /* Textarea — 16px prevents iOS Safari auto-zoom */
    [data-testid="stChatInput"] textarea {{
        font-size: 1rem !important;
        color: {TXT} !important;
        /* iOS Safari uses -webkit-text-fill-color over color */
        -webkit-text-fill-color: {TXT} !important;
    }}
    /* Placeholder — opacity:1 needed for Firefox */
    [data-testid="stChatInput"] textarea::placeholder {{
        color: {MUTED} !important;
        -webkit-text-fill-color: initial !important;
        opacity: 1 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }}
}}
"""
st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
# Force styles on native Streamlit widgets (buttons, chat input) via JS.
# Streamlit 1.57 uses emotion inline styles that CSS !important cannot override.
# We use setProperty(...,'important') on the elements directly, plus a
# MutationObserver so styles survive every React re-render.
_js_c = json.dumps({"card": CARD, "bg": BG, "surface": SURFACE, "txt": TXT, "border": BORDER,
                    "accent": ACCENT, "goldTint": GOLD_TINT,
                    "msgBg": MSG_USER_BG, "msgBorder": MSG_USER_BORDER})
components.html(f"""<script>
(function(){{
  try{{
    var c={_js_c},css={json.dumps(_CSS)},doc=window.parent.document;

    // Keep our <style> as the last sheet in <head>
    function injectCSS(){{
      var el=doc.getElementById('gw');
      if(!el){{el=doc.createElement('style');el.id='gw';}}
      el.textContent=css;
      doc.head.appendChild(el);
    }}

    // Force inline styles on the problem widgets
    function forceStyles(){{
      doc.querySelectorAll('[data-testid="stSidebar"] button').forEach(function(b){{
        b.style.setProperty('background',c.card,'important');
        b.style.setProperty('color',c.txt,'important');
        b.style.setProperty('border-color',c.border,'important');
      }});
      var bot=doc.querySelector('[data-testid="stBottom"]');
      if(bot) bot.style.setProperty('background',c.bg,'important');
      var ci=doc.querySelector('[data-testid="stChatInput"]');
      if(ci){{
        ci.style.setProperty('background',c.surface,'important');
        ci.style.setProperty('border-color',c.border,'important');
      }}
      var ta=doc.querySelector('[data-testid="stChatInput"] textarea');
      if(ta){{
        ta.style.setProperty('background',c.surface,'important');
        ta.style.setProperty('color',c.txt,'important');
      }}
      // Bottom bar child divs (mobile needs explicit bg)
      doc.querySelectorAll('[data-testid="stBottom"] > div').forEach(function(d){{
        d.style.setProperty('background',c.bg,'important');
      }});
    }}

    function apply(){{injectCSS();forceStyles();}}
    apply();
    setTimeout(apply,200);
    setTimeout(apply,800);

    // ── Sidebar: force closed on every true page load ──────────────────
    // stSidebarCollapseButton is always in the DOM (even when sidebar is
    // visually hidden), so a blind click toggles — causing the alternating
    // open/closed every refresh. We check getBoundingClientRect().right > 10
    // to confirm the sidebar is actually on-screen before clicking.
    // window.parent.__gwInit persists across Streamlit soft-reruns so we
    // never auto-collapse while the user is mid-session.
    if(!window.parent.__gwInit){{
      window.parent.__gwInit=true;
      var _att=0;
      function tryCollapse(){{
        var sb=doc.querySelector('[data-testid="stSidebar"]');
        if(sb&&sb.getBoundingClientRect().right>10){{
          // Sidebar is visually open — collapse it
          var btn=doc.querySelector('[data-testid="stSidebarCollapseButton"] button');
          if(btn){{btn.click();return;}}
        }}
        // Not open yet or already closed — keep checking until React settles
        if(++_att<12)setTimeout(tryCollapse,100);
      }}
      tryCollapse();

      // ── Overlay watchdog (defined in the PARENT realm) ───────────────
      // The "thinking" overlay lives in window.parent.document, but the code
      // that creates/removes it runs inside this component's iframe. When
      // Streamlit re-renders or the websocket reconnects, the iframe (and any
      // timers it owns) is destroyed, orphaning the opaque overlay on top of
      // the finished answer — the real "loads forever" symptom. This watchdog
      // is built with the parent's own Function constructor so it executes in
      // the parent realm and keeps running no matter what happens to iframes.
      // It removes the overlay as soon as the real answer is rendered, or once
      // the overlay is older than 7s, whichever comes first.
      try{{
        var _gwKill=new window.parent.Function(
          "var d=document,ov=d.getElementById('gw-chat-overlay');"+
          "if(ov){{var b=+(ov.getAttribute('data-born')||0);"+
          "if(d.querySelector('[data-testid=stChatMessage]')||(Date.now()-b>7000))ov.remove();}}"
        );
        if(window.parent.__gwOverlayWatch)window.parent.clearInterval(window.parent.__gwOverlayWatch);
        window.parent.__gwOverlayWatch=window.parent.setInterval(_gwKill,250);
      }}catch(e){{}}
    }}

    // ── Hide welcome screen the moment a query is fired ───────────────
    // Streamlit batches DOM updates, so the browser shows the old DOM
    // (welcome cards) for the entire engine-call duration. We intercept
    // click/keydown BEFORE React fires and hide the block-container
    // instantly. The MutationObserver restores it once the new DOM
    // (user message + thinking animation) lands.
    function hideWelcomeIfPresent(){{
      // OVERLAY DISABLED — root cause of "loads forever".
      // This injected a fixed, opaque, z-index:999999 overlay into
      // window.parent.document, but every removal mechanism (iframe timer,
      // even a parent-window timer) was cancelled when Streamlit destroyed and
      // recreated this component's iframe on re-render / websocket reconnect.
      // The overlay then sat permanently on top of the fully-rendered answer.
      // Streamlit's own thinking animation already covers the loading state,
      // so we simply do not create the overlay. Nothing can cover the answer.
      return;
      var bc=doc.querySelector('.block-container');
      if(bc&&bc.querySelector('h1')){{   // h1 only on welcome screen
        // Build a chat-style overlay that looks like the real chat window.
        // It sits above the stale welcome DOM and shows the user's question
        // + the thinking animation, so there's no visual break in the UX.
        if(doc.getElementById('gw-chat-overlay'))return;
        var qText=(typeof _gwClickedText!=='undefined'&&_gwClickedText)||'';
        var ov=doc.createElement('div');
        ov.id='gw-chat-overlay';
        ov.setAttribute('data-born', Date.now());  // age stamp for the parent-realm watchdog
        var userBubble=qText?
          '<div style="display:flex;justify-content:flex-end;margin:0.75rem 0 0.375rem;padding:0 0.25rem">'+
            '<div style="background:'+c.msgBg+';border:1px solid '+c.msgBorder+';'+
              'border-radius:12px 12px 3px 12px;padding:0.75rem 1.125rem;'+
              'max-width:76%;font-size:0.9375rem;color:'+c.txt+';line-height:1.72;word-wrap:break-word">'+
              qText.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')+
            '</div></div>':'';
        ov.innerHTML=userBubble+
          '<div style="display:flex;gap:0.75rem;padding:0.625rem 0;align-items:flex-start">'+
            '<div style="width:34px;height:34px;min-width:34px;flex-shrink:0;border-radius:50%;'+
              'background:'+c.goldTint+';border:1px solid '+c.accent+';'+
              'display:flex;align-items:center;justify-content:center;font-size:1rem;color:'+c.accent+'">◈</div>'+
            '<div style="background:'+c.card+';border:1px solid '+c.border+';'+
              'border-radius:4px 12px 12px 12px;padding:0.75rem 1rem;'+
              'display:flex;flex-direction:column;gap:0.45rem;min-width:220px">'+
              '<div style="display:flex;gap:5px;align-items:center">'+
                '<div class="gw-dot"></div>'+
                '<div class="gw-dot" style="animation-delay:0.18s"></div>'+
                '<div class="gw-dot" style="animation-delay:0.36s"></div>'+
              '</div>'+
              '<div class="gw-thinking-texts">'+
                '<span class="gw-t1">Searching Wikipedia articles…</span>'+
                '<span class="gw-t2">Querying VRTI Knowledge Graph…</span>'+
                '<span class="gw-t3">Analysing retrieved sources…</span>'+
                '<span class="gw-t4">Composing answer…</span>'+
              '</div>'+
            '</div></div>';
        doc.body.appendChild(ov);
        // ROBUST REMOVAL. The previous poll ran inside THIS component's iframe,
        // but the overlay lives in window.parent.document. Whenever Streamlit
        // re-rendered (or the websocket reconnected) it recreated the iframe and
        // killed the poll, leaving this fixed, opaque, z-index:999999 overlay
        // covering the finished answer forever — the real "loads forever" bug.
        // Schedule the watchdog on the PARENT window so it survives iframe
        // recreation, tear the overlay down as soon as the chat has rendered,
        // and keep a hard unconditional safety net no matter what.
        var _pwin = window.parent || window;
        var _t0 = Date.now();
        function _killOverlay(){{
          var el=doc.getElementById('gw-chat-overlay');
          if(el) el.remove();
        }}
        var _poll=_pwin.setInterval(function(){{
          var bc2=doc.querySelector('.block-container');
          var chatRendered=!!doc.querySelector('[data-testid="stChatMessage"]');
          var welcomeGone=!bc2||(!bc2.querySelector('h1')&&!bc2.querySelector('[data-testid="stColumn"]'));
          if(chatRendered||welcomeGone||(Date.now()-_t0)>6000){{
            _pwin.clearInterval(_poll);
            _killOverlay();
          }}
        }},200);
        // Absolute safety net, independent of the interval and the iframe.
        _pwin.setTimeout(_killOverlay, 8000);
      }}
    }}

    function attachQueryInterceptors(){{
      // Suggestion card buttons — capture button text so overlay can show it
      doc.querySelectorAll('.block-container .stButton button').forEach(function(b){{
        if(b._gwI)return; b._gwI=true;
        b.addEventListener('click',function(){{
          window._gwClickedText=b.innerText.trim();
          hideWelcomeIfPresent();
        }},true);
      }});
      // Chat input: Enter key
      var ta=doc.querySelector('[data-testid="stChatInput"] textarea');
      if(ta&&!ta._gwI){{
        ta._gwI=true;
        ta.addEventListener('keydown',function(e){{
          if(e.key==='Enter'&&!e.shiftKey){{
            window._gwClickedText=ta.value.trim();
            hideWelcomeIfPresent();
          }}
        }},true);
      }}
      // Chat input: submit button
      var sb=doc.querySelector('[data-testid="stChatInput"] button');
      if(sb&&!sb._gwI){{
        sb._gwI=true;
        sb.addEventListener('click',function(){{
          var ta2=doc.querySelector('[data-testid="stChatInput"] textarea');
          window._gwClickedText=ta2?ta2.value.trim():'';
          hideWelcomeIfPresent();
        }},true);
      }}
    }}
    // Pin the "Home" button just to the LEFT of the chat input, measured live
    // so it stays beside the input at any window width (no st-key in this
    // Streamlit version, so we tag it by label and position it here).
    function ensureHomeButton(){{
      // A single custom Home button pinned top-right (just left of the ⋮ menu).
      // Shown only once a conversation has started. Clicking it reloads the app,
      // which starts a fresh Streamlit session → the welcome (home) screen.
      // Built as our own element (not a Streamlit button) to avoid duplicate /
      // mis-positioning problems, and wired with a PARENT-realm onclick so it
      // keeps working after Streamlit recreates this component's iframe.
      var inChat = !!doc.querySelector('[data-testid="stChatMessage"]');
      var existing = doc.getElementById('gw-home-top');
      if(!inChat){{ if(existing) existing.remove(); return; }}
      if(existing) return;
      var b = doc.createElement('button');
      b.id = 'gw-home-top';
      b.type = 'button';
      b.innerHTML = '🏠 Home';
      b.title = 'Back to home';
      b.style.cssText =
        'position:fixed;top:0.6rem;right:4rem;z-index:1000000;'+
        'background:'+c.card+';border:1px solid '+c.border+';color:'+c.txt+';'+
        'border-radius:12px;padding:0.45rem 0.85rem;font-size:0.85rem;'+
        'font-weight:600;font-family:Inter,sans-serif;cursor:pointer;'+
        'box-shadow:0 2px 10px rgba(0,0,0,0.18);line-height:1;'+
        'display:flex;align-items:center;gap:0.35rem;';
      // parent-realm handler → survives iframe teardown
      try {{ b.onclick = new window.parent.Function('location.reload()'); }}
      catch(e) {{ b.onclick = function(){{ try{{window.parent.location.reload();}}catch(_e){{}} }}; }}
      b.addEventListener('mouseenter', function(){{ b.style.borderColor=c.accent; b.style.color=c.accent; }});
      b.addEventListener('mouseleave', function(){{ b.style.borderColor=c.border; b.style.color=c.txt; }});
      doc.body.appendChild(b);
    }}

    attachQueryInterceptors();
    ensureHomeButton();
    setTimeout(function(){{ attachQueryInterceptors(); ensureHomeButton(); }},500);

    // Debounced MutationObserver — re-applies styles and re-attaches interceptors
    var timer;
    new MutationObserver(function(){{
      clearTimeout(timer);
      timer=setTimeout(function(){{
        forceStyles();
        attachQueryInterceptors();
        ensureHomeButton();
      }},50);
    }}).observe(doc.body,{{childList:true,subtree:true}});

  }}catch(e){{}}
}})();
</script>""", height=0, scrolling=False)


# ── RAG Engine ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_rag_engine():
    try:
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            st.error("GROQ_API_KEY not found. Add it to your Space secrets.")
            st.info("Get your free Groq key at: https://console.groq.com/keys")
            st.stop()

        box = st.container()
        success, _ = ensure_dataset_files(progress_container=box)
        if not success:
            st.error("Failed to load dataset files.")
            st.stop()

        return IrelandRAGEngine(
            chunks_file="dataset/wikipedia_ireland/chunks.json",
            graphrag_index_file="dataset/wikipedia_ireland/graphrag_index.json",
            groq_api_key=groq_api_key,
            groq_model="llama-3.3-70b-versatile",
            use_cache=True
        )
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()


engine = load_rag_engine()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:

    # ── Branding + theme toggle ───────────────────────
    st.markdown(f"""
    <div style="display:flex;align-items:flex-start;justify-content:space-between;
                padding:0 0 1rem;border-bottom:1px solid {BORDER};margin-bottom:0.25rem">
        <div>
            <p style="font-family:'Playfair Display',Georgia,serif;
                      font-size:1rem;font-weight:600;color:{TXT};
                      margin:0 0 0.2rem;letter-spacing:-0.01em;line-height:1.2">
                GraphWiz Ireland
            </p>
            <p style="font-size:0.6rem;color:{MUTED};margin:0;font-weight:500;
                      letter-spacing:0.12em;text-transform:uppercase">
                Irish History Research
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    lbl = "Light mode" if DM else "Dark mode"
    if st.button(lbl, key="theme_toggle", use_container_width=True):
        st.session_state.dark_mode = not DM
        st.rerun()

    # ── Knowledge base stats ───────────────────────────
    stats = engine.get_stats()
    chunks      = stats['total_chunks']
    docs_fmt    = f"{chunks // 1000}K" if chunks >= 1000 else str(chunks)
    vrti_people = sum(CENTURY_COUNTS.values())
    vrti_places = PLACES_COUNT
    people_fmt  = f"{vrti_people:,}"
    places_fmt  = f"{vrti_places:,}"

    st.markdown(f"""
    <p class="sb-label">Knowledge Base</p>
    <div class="stat-row">
        <div class="stat-pill" data-tip="Wikipedia articles about Ireland — places, events, culture, and general history.">
            <span class="stat-label">Articles</span>
            <span class="stat-value">{docs_fmt}</span>
        </div>
        <div class="stat-pill" data-tip="{people_fmt} biographical records of notable Irish people (Dictionary of Irish Biography) — names, dates, gender, portraits, historical era, and links to Wikidata.">
            <span class="stat-label">VRTI People</span>
            <span class="stat-value accent">{people_fmt}</span>
        </div>
    </div>
    <div class="stat-row" style="margin-top:-0.25rem">
        <div class="stat-pill" data-tip="{places_fmt} Irish place records from the VRTI present-day-places graph — used to resolve birth &amp; death locations, county &amp; province hierarchies, and map coordinates (WKT) for every person.">
            <span class="stat-label">VRTI Places</span>
            <span class="stat-value accent">{places_fmt}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Search behaviour ───────────────────────────────
    st.markdown('<p class="sb-label" style="margin-top:1rem">Search Behaviour</p>',
                unsafe_allow_html=True)

    st.session_state.settings['top_k'] = st.slider(
        "Research depth", min_value=3, max_value=10,
        value=st.session_state.settings['top_k'],
        format="%d",
        help="How many documents the assistant reads before composing an answer. Higher = more thorough, lower = faster. 5 is a good starting point."
    )

    st.session_state.settings['semantic_weight'] = st.slider(
        "Search style", min_value=0.0, max_value=1.0,
        value=st.session_state.settings['semantic_weight'], step=0.1,
        format="%.1f",
        help="Controls how the assistant finds relevant documents. Left (0) = matches your exact words. Right (1) = understands the meaning behind your question. Centre works well for most queries."
    )
    sw = st.session_state.settings['semantic_weight']
    if sw <= 0.3:
        _sw_label = "Exact wording"
    elif sw >= 0.7:
        _sw_label = "Meaning & context"
    else:
        _sw_label = "Balanced"
    st.markdown(
        f"<p style='font-size:0.7rem;color:{MUTED};margin:-0.25rem 0 0'>"
        f"Style: {_sw_label}</p>",
        unsafe_allow_html=True
    )

    # ── Reference libraries ────────────────────────────
    st.markdown('<p class="sb-label" style="margin-top:1rem">Reference Libraries</p>',
                unsafe_allow_html=True)

    st.session_state.settings['use_vrti_kg'] = st.checkbox(
        "VRTI Knowledge Graph",
        value=st.session_state.settings['use_vrti_kg'],
        help="A scholarly database of detailed biographies for notable Irish people — covering birth, death, family, occupation, and historical relationships. Best for questions about specific individuals."
    )
    st.session_state.settings['use_wikipedia'] = st.checkbox(
        "Wikipedia Ireland",
        value=st.session_state.settings.get('use_wikipedia', True),
        help="Over 86,000 Wikipedia articles about Ireland — places, events, movements, culture, and general history. Best for broader questions beyond individual people."
    )

    # ── Conversation ───────────────────────────────────
    st.markdown('<p class="sb-label" style="margin-top:1rem">Conversation</p>',
                unsafe_allow_html=True)

    ac1, ac2 = st.columns(2)
    with ac1:
        if st.button("New chat", key="clear_chat", use_container_width=True,
                     help="Start a fresh conversation and clear the current chat history."):
            st.session_state.chat_history = []
            st.rerun()
    with ac2:
        if st.button("Refresh", key="clear_cache", use_container_width=True,
                     help="Clear saved answers so the assistant fetches fresh results for your next question."):
            engine.clear_cache()
            st.rerun()


# ── Welcome state ─────────────────────────────────────────────────────────────
if (not st.session_state.chat_history
        and 'processing_query' not in st.session_state
        and 'pending_query' not in st.session_state):

    st.markdown(f"""
    <div style="padding:3.5rem 0.5rem 2rem;max-width:600px;margin:0 auto">

      <!-- Kicker -->
      <p style="text-align:center;font-size:0.6875rem;font-weight:700;
                text-transform:uppercase;letter-spacing:0.18em;
                color:{ACCENT};margin:0 0 1.375rem">
        Irish History Research
      </p>

      <!-- Divider + heading -->
      <div style="display:flex;align-items:center;gap:1rem;margin-bottom:1.375rem">
        <div style="flex:1;height:1px;background:{BORDER}"></div>
        <h1 style="font-family:'Playfair Display',Georgia,serif;
                   font-size:2.25rem;font-weight:700;font-style:italic;
                   color:{TXT};margin:0;line-height:1.12;
                   letter-spacing:-0.02em;white-space:nowrap">
          Ask anything
        </h1>
        <div style="flex:1;height:1px;background:{BORDER}"></div>
      </div>

      <!-- Sub-headline -->
      <p style="text-align:center;font-size:1rem;font-weight:400;
                color:{TXT};margin:0 0 0.5rem;line-height:1.55;
                font-family:'Playfair Display',Georgia,serif">
        about <span style="color:{ACCENT};font-style:italic">people, places</span>
        &amp; historic events
      </p>

      <!-- Body -->
      <p style="text-align:center;font-size:0.8125rem;color:{MUTED};
                line-height:1.7;max-width:460px;margin:0 auto">
        Grounded in 86,316 Wikipedia articles, the VRTI (Virtual Treasury of Ireland) Knowledge Graph, and associated sources — every answer is cited.
      </p>

    </div>
    """, unsafe_allow_html=True)

    # ── Starter question cards ─────────────────────────
    st.markdown(
        f"<p style='font-size:0.6rem;font-weight:700;text-transform:uppercase;"
        f"letter-spacing:0.16em;color:{MUTED};margin:0.5rem 0 1.25rem;text-align:center'>"
        f"Not sure where to start? Pick a question below</p>",
        unsafe_allow_html=True
    )

    categories = [
        {
            "icon": "👤",
            "label": "People",
            "note": None,
            "questions": [
                "Who was Michael Collins?",
                "Tell me about Constance Markievicz",
            ],
        },
        {
            "icon": "📍",
            "label": "Places",
            "note": None,
            "questions": [
                "What is the history of Dublin?",
                "Tell me about the Hill of Tara",
            ],
        },
        {
            "icon": "📅",
            "label": "Historic Events",
            "note": "Answers may be less detailed for events — best results come from people & places.",
            "questions": [
                "What happened during the Easter Rising of 1916?",
                "What was the Great Famine and what caused it?",
            ],
        },
    ]

    _qi = 0
    for cat in categories:
        note_html = (
            f"<span style='font-size:0.65rem;font-weight:400;color:{MUTED};"
            f"font-style:italic;margin-left:0.5rem'>{cat['note']}</span>"
            if cat["note"] else ""
        )
        st.markdown(
            f"<p style='font-size:0.7rem;font-weight:700;text-transform:uppercase;"
            f"letter-spacing:0.12em;color:{ACCENT};margin:1rem 0 0.4rem'>"
            f"{cat['icon']}&nbsp; {cat['label']}{note_html}</p>",
            unsafe_allow_html=True
        )
        c1, c2 = st.columns(2, gap="small")
        for j, q in enumerate(cat["questions"]):
            with (c1 if j == 0 else c2):
                if st.button(q, key=f"sug_{_qi}", use_container_width=True):
                    st.session_state.chat_history.append({'role': 'user', 'content': q})
                    st.session_state.processing_query = q
                    st.rerun()
            _qi += 1

    st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)


# ── Chat messages ─────────────────────────────────────────────────────────────
else:
    for idx, msg in enumerate(st.session_state.chat_history):

        if msg['role'] == 'user':
            _safe = _html.escape(msg['content'])
            st.markdown(f"""
<div style="display:flex;justify-content:flex-end;margin:0.75rem 0 0.375rem;padding:0 0.25rem">
  <div style="background:{MSG_USER_BG};border:1px solid {MSG_USER_BORDER};
              border-radius:12px 12px 3px 12px;padding:0.75rem 1.125rem;
              max-width:76%;font-size:0.9375rem;color:{TXT};line-height:1.72;
              word-wrap:break-word;word-break:break-word;
              box-shadow:{SHADOW}">
    {_safe}
  </div>
</div>""", unsafe_allow_html=True)

        elif msg['role'] == 'assistant':
            with st.chat_message("assistant"):
                result = msg.get('result', {})

                # ── Collect all portrait citations ─────────────────
                portrait_cites = []
                if result:
                    for _c in result.get('citations', []):
                        _purl = _c.get('portrait_url', '')
                        if _purl.startswith('http'):
                            if _purl.startswith('http://'):
                                _purl = 'https://' + _purl[7:]
                            portrait_cites.append({**_c, 'portrait_url': _purl})

                # ── Render answer + portrait(s) ────────────────────
                if len(portrait_cites) == 1:
                    # Single portrait: classic side-by-side layout
                    col_ans, col_pic = st.columns([3, 1], gap="medium")
                    with col_ans:
                        st.markdown(msg['content'])
                    with col_pic:
                        pc = portrait_cites[0]
                        pname = (pc.get('source', '')
                                 .replace('Dictionary of Irish Biography – ', '')
                                 .replace('Wikidata – ', ''))
                        _render_portrait(pc['portrait_url'], caption=pname)
                else:
                    # No portrait or multiple portraits: full-width answer
                    st.markdown(msg['content'])

                    if len(portrait_cites) > 1:
                        # Portrait grid (up to 8, ≤ 4 per row)
                        _grid = portrait_cites[:8]
                        _ncols = min(4, len(_grid))
                        st.markdown(
                            f"<p style='font-size:0.7rem;font-weight:700;"
                            f"text-transform:uppercase;letter-spacing:0.12em;"
                            f"color:{MUTED};margin:1.25rem 0 0.5rem'>"
                            f"Portraits &nbsp;·&nbsp; "
                            f"<span style='font-weight:400'>"
                            f"{len(_grid)} of {len(portrait_cites)} shown"
                            f"</span></p>",
                            unsafe_allow_html=True
                        )
                        _gcols = st.columns(_ncols)
                        for _gi, _pc in enumerate(_grid):
                            with _gcols[_gi % _ncols]:
                                _pn = (_pc.get('source', '')
                                       .replace('Dictionary of Irish Biography – ', '')
                                       .replace('Wikidata – ', ''))
                                _render_portrait(_pc['portrait_url'],
                                                 caption=_pn, credit=False)
                        st.markdown(
                            f"<p style='font-size:0.65rem;color:{MUTED};"
                            f"margin:0.25rem 0 0'>📷 Wikimedia Commons</p>",
                            unsafe_allow_html=True
                        )

                # ── Map: birth/death place pins ────────────────────
                if result:
                    _map_markers = []
                    _seen_wkt = set()
                    for _ctx in result.get('retrieved_contexts', []):
                        _ctxname = _ctx.get('source_title', 'Unknown')
                        for _kind in ('birth', 'death'):
                            _wkt = _ctx.get(f'{_kind}_wkt', '')
                            if _wkt and _wkt not in _seen_wkt:
                                _coords = _parse_wkt(_wkt)
                                if _coords:
                                    _map_markers.append({
                                        'type': _kind,
                                        'lat': _coords[0],
                                        'lon': _coords[1],
                                        'name': _ctxname
                                    })
                                    _seen_wkt.add(_wkt)
                        # Place queries: a single location marker from VRTI/Logainm
                        _pwkt = _ctx.get('place_wkt', '')
                        if _pwkt and _pwkt not in _seen_wkt:
                            _pcoords = _parse_wkt(_pwkt)
                            if _pcoords:
                                _map_markers.append({
                                    'type': 'place',
                                    'lat': _pcoords[0],
                                    'lon': _pcoords[1],
                                    'name': (_ctx.get('person_name')
                                             or _ctxname.replace('VRTI Places – ', ''))
                                })
                                _seen_wkt.add(_pwkt)
                    if _map_markers:
                        st.markdown(
                            f"<p style='font-size:0.7rem;font-weight:700;"
                            f"text-transform:uppercase;letter-spacing:0.12em;"
                            f"color:{MUTED};margin:1.25rem 0 0.5rem'>"
                            f"Places on map &nbsp;·&nbsp; "
                            f"<span style='font-weight:400;color:{MUTED}'>"
                            f"{len(_map_markers)} location{'s' if len(_map_markers)!=1 else ''}"
                            f"</span></p>",
                            unsafe_allow_html=True
                        )
                        _render_leaflet_map(_map_markers)

                if result:
                    cached  = result.get('cached', False)
                    t       = result.get('response_time', 0)
                    n       = len(result.get('citations', []))
                    tag     = "Cached" if cached else "Live"
                    st.caption(f"{tag}  ·  {t:.2f}s  ·  {n} sources")

                    # ── Sources + Query Details side-by-side ───────
                    _exc1, _exc2 = st.columns([3, 2], gap="medium")

                    with _exc1:
                      with st.expander(f"Sources  ({n})", expanded=False):
                        for cite in result.get('citations', []):
                            src_t   = cite.get('source_type', 'wikipedia')
                            url     = cite.get('url', '')
                            vrti_uri = cite.get('vrti_uri', '')

                            if src_t in ('vrti-kg', 'vrti-kg-place'):
                                bc, bt   = 'bdg-vrti', 'VRTI'
                                is_dib   = 'Dictionary of Irish Biography' in cite.get('source', '')
                                is_place = src_t == 'vrti-kg-place'
                                # Strip DIB / VRTI-Places prefixes from display name
                                disp_name = (cite['source']
                                             .replace('Dictionary of Irish Biography – ', '')
                                             .replace('VRTI Places – ', ''))
                                # Title links to VRTI URI if present, else existing URL
                                title_href = vrti_uri if (vrti_uri and vrti_uri.startswith('http')) else url
                                if title_href and title_href.startswith('http'):
                                    title_html = (
                                        f"<a href='{title_href}' target='_blank' "
                                        f"style='color:{ACCENT};text-decoration:none;"
                                        f"font-size:0.875rem;margin-left:0.15rem'>"
                                        f"{disp_name}</a>"
                                    )
                                else:
                                    title_html = (
                                        f"<span style='font-size:0.875rem;"
                                        f"margin-left:0.15rem;color:{TXT}'>{disp_name}</span>"
                                    )
                                # VRTI KG link row
                                vrti_row = ""
                                if vrti_uri and vrti_uri.startswith('http'):
                                    vrti_row = (
                                        f"<div style='margin-top:0.4rem;display:flex;align-items:center;gap:0.4rem'>"
                                        f"<span style='font-size:0.62rem;font-weight:800;text-transform:uppercase;"
                                        f"letter-spacing:0.08em;color:{ACCENT2};background:rgba(61,122,89,0.12);"
                                        f"border:1px solid rgba(61,122,89,0.3);border-radius:4px;padding:0.1rem 0.4rem'>VRTI</span>"
                                        f"<a href='{vrti_uri}' target='_blank' "
                                        f"style='font-size:0.78rem;color:{ACCENT2};text-decoration:none'>"
                                        f"🔗 View in KG Explorer</a>"
                                        f"</div>"
                                    )
                                # DIB link row — only when citation is from Dictionary of Irish Biography
                                dib_row = ""
                                if is_dib and url and url.startswith('http'):
                                    dib_row = (
                                        f"<div style='margin-top:0.25rem;display:flex;align-items:center;gap:0.4rem'>"
                                        f"<span style='font-size:0.62rem;font-weight:800;text-transform:uppercase;"
                                        f"letter-spacing:0.08em;color:{ACCENT};background:{GOLD_TINT};"
                                        f"border:1px solid {MSG_USER_BORDER};border-radius:4px;padding:0.1rem 0.4rem'>DIB</span>"
                                        f"<a href='{url}' target='_blank' "
                                        f"style='font-size:0.78rem;color:{ACCENT};text-decoration:none'>"
                                        f"📖 Dictionary of Irish Biography</a>"
                                        f"</div>"
                                    )
                                # Wikipedia link row — for places, link to the
                                # place's Wikipedia article (the people path gets
                                # its Wikipedia links from the separate wiki
                                # citations).
                                wiki_row = ""
                                if is_place and disp_name:
                                    from urllib.parse import quote as _q
                                    _wiki = ("https://en.wikipedia.org/wiki/"
                                             + _q(disp_name.strip().replace(' ', '_')))
                                    wiki_row = (
                                        f"<div style='margin-top:0.25rem;display:flex;align-items:center;gap:0.4rem'>"
                                        f"<span style='font-size:0.62rem;font-weight:800;text-transform:uppercase;"
                                        f"letter-spacing:0.08em;color:{ACCENT};background:{GOLD_TINT};"
                                        f"border:1px solid {MSG_USER_BORDER};border-radius:4px;padding:0.1rem 0.4rem'>WIKI</span>"
                                        f"<a href='{_wiki}' target='_blank' "
                                        f"style='font-size:0.78rem;color:{ACCENT};text-decoration:none'>"
                                        f"📖 Wikipedia article</a>"
                                        f"</div>"
                                    )
                                extra_html = vrti_row + dib_row + wiki_row
                            else:
                                bc, bt   = 'bdg-wiki', 'Wiki'
                                extra_html = ""
                                if url and url.startswith('http'):
                                    title_html = (
                                        f"<a href='{url}' target='_blank' "
                                        f"style='color:{ACCENT};text-decoration:none;"
                                        f"font-size:0.875rem;margin-left:0.15rem'>"
                                        f"{cite['source']}</a>"
                                    )
                                else:
                                    title_html = (
                                        f"<span style='font-size:0.875rem;"
                                        f"margin-left:0.15rem;color:{TXT}'>"
                                        f"{cite['source']}</span>"
                                    )

                            st.markdown(f"""
<div class='src-card'>
  <span class='src-badge {bc}'>{bt}</span>
  <strong style='font-size:0.875rem'>[{cite['id']}]</strong>
  {title_html}
  <div style='color:{MUTED};font-size:0.75rem;margin-top:0.25rem'>
    Relevance: <strong style='color:{TXT}'>{cite['relevance_score']:.3f}</strong>
  </div>
  {extra_html}
</div>""", unsafe_allow_html=True)

                    with _exc2:
                      with st.expander("Query Details", expanded=False):

                        # ── Question ───────────────────────────────
                        _q = _html.escape(msg.get('query', ''))
                        st.markdown(
                            f"<p style='font-size:0.65rem;font-weight:700;"
                            f"text-transform:uppercase;letter-spacing:0.12em;"
                            f"color:{MUTED};margin:0 0 0.2rem'>Question</p>"
                            f"<p style='font-size:0.875rem;color:{TXT};"
                            f"line-height:1.55;margin:0 0 0.9rem;font-style:italic'>"
                            f"&ldquo;{_q}&rdquo;</p>",
                            unsafe_allow_html=True
                        )

                        # ── Performance grid ────────────────────────
                        _tot = result.get('response_time', 0)
                        _ret = result.get('retrieval_time', 0)
                        _gen = result.get('generation_time', 0)
                        _cac = result.get('cached', False)
                        _n_src = len(result.get('citations', []))
                        _v_cnt = result.get('vrti_results_count', 0)

                        def _tile(label, val, accent=False):
                            col = ACCENT if accent else TXT
                            return (
                                f"<div style='background:{BG};border:1px solid {BORDER};"
                                f"border-radius:7px;padding:0.35rem 0.6rem'>"
                                f"<p style='font-size:0.58rem;font-weight:700;"
                                f"text-transform:uppercase;letter-spacing:0.1em;"
                                f"color:{MUTED};margin:0'>{label}</p>"
                                f"<p style='font-size:0.9rem;font-weight:700;"
                                f"color:{col};margin:0;line-height:1.2'>{val}</p></div>"
                            )

                        st.markdown(
                            f"<div style='display:grid;grid-template-columns:1fr 1fr;"
                            f"gap:0.375rem;margin-bottom:0.875rem'>"
                            + _tile("Total time",  f"{_tot:.2f}s")
                            + _tile("Cached",      "Yes" if _cac else "No", accent=_cac)
                            + _tile("Retrieval",   f"{_ret:.2f}s")
                            + _tile("Generation",  f"{_gen:.2f}s")
                            + _tile("Sources",     str(_n_src))
                            + _tile("VRTI facts",  str(_v_cnt), accent=bool(_v_cnt))
                            + "</div>",
                            unsafe_allow_html=True
                        )

                        # ── Query intent tags ───────────────────────
                        qi = result.get('query_intent')
                        if qi:
                            _tags = []
                            _tag_style = (
                                f"display:inline-block;background:{CARD};"
                                f"border:1px solid {BORDER};border-radius:5px;"
                                f"padding:0.15rem 0.5rem;font-size:0.72rem;"
                                f"color:{TXT};margin:0 0.25rem 0.25rem 0"
                            )
                            if qi.get('type'):
                                _tags.append(
                                    f"<span style='{_tag_style}'>"
                                    f"<span style='color:{MUTED}'>type </span>"
                                    f"<b>{qi['type']}</b></span>"
                                )
                            if qi.get('year_range'):
                                _yr = qi['year_range']
                                _tags.append(
                                    f"<span style='{_tag_style}'>"
                                    f"<span style='color:{MUTED}'>years </span>"
                                    f"<b>{_yr[0]}–{_yr[1]}</b></span>"
                                )
                            for _occ in qi.get('occupation_keywords', []):
                                _tags.append(
                                    f"<span style='{_tag_style}'>"
                                    f"<span style='color:{MUTED}'>occ </span>"
                                    f"<b>{_occ}</b></span>"
                                )
                            for _ent in qi.get('entity_names', [])[:3]:
                                _tags.append(
                                    f"<span style='{_tag_style}'>"
                                    f"<span style='color:{MUTED}'>entity </span>"
                                    f"<b>{_html.escape(_ent)}</b></span>"
                                )
                            if _tags:
                                st.markdown(
                                    f"<p style='font-size:0.65rem;font-weight:700;"
                                    f"text-transform:uppercase;letter-spacing:0.12em;"
                                    f"color:{MUTED};margin:0 0 0.35rem'>Intent</p>"
                                    + "".join(_tags),
                                    unsafe_allow_html=True
                                )

                        # ── Agent timings ───────────────────────────
                        ar = result.get('agent_results', {})
                        if ar:
                            _label_map = {
                                'query_analysis':      ('🔍', 'Analysis'),
                                'sparql_generation':   ('⚙️',  'SPARQL gen'),
                                'kg_retrieval':        ('🗄️',  'KG retrieval'),
                                'wikipedia_retrieval': ('📖', 'Wikipedia'),
                                'synthesis':           ('✍️',  'Synthesis'),
                                'reverse_search':      ('🔄', 'Reverse search'),
                                'place_query':         ('📍', 'Place query'),
                            }
                            _rows_html = []
                            for _k, _info in ar.items():
                                if not (isinstance(_info, dict) and 'time' in _info):
                                    continue
                                _ico, _lbl = _label_map.get(_k, ('·', _k))
                                _ok_col = ACCENT2 if _info.get('success', True) else "#e45858"
                                _cnt_str = (
                                    f"<span style='color:{MUTED};font-size:0.68rem'>"
                                    f" · {_info['results_count']} results</span>"
                                    if 'results_count' in _info else ""
                                )
                                _rows_html.append(
                                    f"<div style='display:flex;justify-content:space-between;"
                                    f"align-items:center;padding:0.2rem 0;"
                                    f"border-bottom:1px solid {BORDER}'>"
                                    f"<span style='font-size:0.78rem;color:{TXT}'>"
                                    f"{_ico} {_lbl}{_cnt_str}</span>"
                                    f"<span style='font-size:0.78rem;font-weight:600;"
                                    f"color:{_ok_col};font-variant-numeric:tabular-nums'>"
                                    f"{_info['time']}</span></div>"
                                )
                            if _rows_html:
                                st.markdown(
                                    f"<p style='font-size:0.65rem;font-weight:700;"
                                    f"text-transform:uppercase;letter-spacing:0.12em;"
                                    f"color:{MUTED};margin:0.75rem 0 0.35rem'>Agent pipeline</p>"
                                    + "".join(_rows_html),
                                    unsafe_allow_html=True
                                )

    # ── Thinking animation — inline at the bottom of the chat stream ──────────
    if 'processing_query' in st.session_state:
        st.markdown(f"""
<div style="display:flex;gap:0.75rem;padding:0.625rem 0;align-items:flex-start;
            animation:fadeSlideUp 0.3s ease forwards">
  <div style="width:34px;height:34px;min-width:34px;flex-shrink:0;
              border-radius:50%;background:{GOLD_TINT};border:1px solid {ACCENT};
              display:flex;align-items:center;justify-content:center;
              font-size:1rem;color:{ACCENT}">◈</div>
  <div style="background:{CARD};border:1px solid {BORDER};
              border-radius:4px 12px 12px 12px;padding:0.75rem 1rem;
              display:flex;flex-direction:column;gap:0.45rem;min-width:220px">
    <div style="display:flex;gap:5px;align-items:center">
      <div class="gw-dot"></div>
      <div class="gw-dot" style="animation-delay:0.18s"></div>
      <div class="gw-dot" style="animation-delay:0.36s"></div>
    </div>
    <div class="gw-thinking-texts">
      <span class="gw-t1">Searching Wikipedia articles…</span>
      <span class="gw-t2">Querying VRTI Knowledge Graph…</span>
      <span class="gw-t3">Analysing retrieved sources…</span>
      <span class="gw-t4">Composing answer…</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# NOTE: the Home button is created by the injected JS (ensureHomeButton) as a
# single custom element pinned top-right — see the components.html block. That
# approach avoids the duplicate/positioning problems of a Streamlit button.


# ── Chat input ────────────────────────────────────────────────────────────────
pending = None
if 'pending_query' in st.session_state:
    pending = st.session_state.pending_query
    del st.session_state.pending_query

if typed := st.chat_input("Ask about Irish history…"):
    pending = typed

# ── Step 1: user submits → add message to history and rerun immediately
#    so the question bubble appears before we start processing.
if pending and pending.strip():
    st.session_state.chat_history.append({'role': 'user', 'content': pending})
    st.session_state.processing_query = pending
    st.rerun()

# ── Step 2: process (thinking animation shown above inside the chat else-block)
if 'processing_query' in st.session_state:
    pq = st.session_state.processing_query
    del st.session_state.processing_query

    # Never let a stalled or failed pipeline leave the spinner up forever.
    # The query runs in a worker thread guarded by a hard wall-clock cap, so
    # even a network call that hangs with no timeout of its own can't freeze
    # the UI — after QUERY_TIMEOUT_S we surface a clear message and recover.
    # A plain try/except is not enough on its own: it catches exceptions but
    # not hangs, which is the failure mode we see on the shared Space network.
    QUERY_TIMEOUT_S = 75

    import concurrent.futures as _futures
    import traceback as _traceback

    # Read settings in the MAIN thread — st.session_state is not accessible
    # from the worker thread, so capture plain values and pass them in.
    _settings        = st.session_state.settings
    _top_k           = _settings['top_k']
    _semantic_weight = _settings['semantic_weight']
    _use_vrti_kg     = _settings['use_vrti_kg']
    _use_wikipedia   = _settings.get('use_wikipedia', True)

    def _run_query():
        return engine.answer_question(
            question=pq,
            top_k=_top_k,
            semantic_weight=_semantic_weight,
            keyword_weight=1.0 - _semantic_weight,
            use_community_context=False,
            use_vrti_kg=_use_vrti_kg,
            use_wikipedia=_use_wikipedia,
        )

    try:
        with _futures.ThreadPoolExecutor(max_workers=1) as _ex:
            result = _ex.submit(_run_query).result(timeout=QUERY_TIMEOUT_S)

        st.session_state.chat_history.append({
            'role': 'assistant',
            'content': result['answer'],
            'result': result,
            'query': pq
        })
    except _futures.TimeoutError:
        print(f"[ERROR] Query timed out after {QUERY_TIMEOUT_S}s: {pq!r}",
              flush=True)
        st.session_state.chat_history.append({
            'role': 'assistant',
            'content': (
                "Sorry — that search took too long and timed out. The shared "
                "Space network sometimes rate-limits the external services "
                "(the language model and Wikidata), which slows things to a "
                "crawl. Please try again — it usually works on a second attempt."
            ),
            'query': pq
        })
    except Exception as e:
        _traceback.print_exc()  # full trace lands in the Space runtime logs
        st.session_state.chat_history.append({
            'role': 'assistant',
            'content': (
                "Sorry — I couldn't complete that search. This is usually a "
                "temporary issue reaching an external service (the language "
                "model or Wikidata/Wikipedia), which can happen on the shared "
                "Space network. Please try again in a moment.\n\n"
                f"_Technical detail: {type(e).__name__}: {e}_"
            ),
            'query': pq
        })

    st.rerun()
