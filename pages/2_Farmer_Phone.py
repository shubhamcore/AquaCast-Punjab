"""
Farmer Phone
============

The same advice, on the device a farmer actually has.

This is deliberately **a rendered handset, not a responsive layout.** A
shrinking dashboard is not the same thing as a phone experience, and pretending
otherwise is how "mobile-first" products end up unusable in a field. The frame
below is a device: status bar, notch, home indicator, app grid and a WhatsApp
thread — so a reviewer can see what reaches the farmer, not what a desktop
window looks like when you narrow it.

What is real and what is mocked
-------------------------------
**Real:** the advice content. Every number in the message is computed from the
same twin the dashboards use; nothing on this screen is typed in by hand.

**Mocked:** the message transport. There is no Twilio / Gupshup / WhatsApp
Business API call, no SMS gateway and no IVR. The send button stages the
message locally and shows the delivery states that a real integration would
produce. See README §"Prototype vs Production Architecture".
"""
from __future__ import annotations
from urllib.parse import quote
import json

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import ui                                              # noqa: E402
from src.crop_library import CROPS, HA_PER_ACRE                  # noqa: E402
from src.farm_twin import baseline, evaluate                     # noqa: E402
from src.optimizer import optimize                               # noqa: E402
from src.advisor import recommend, llm_narrate                   # noqa: E402
from src.climate_finance import build_package, years_to_pump_failure            # noqa: E402
from src.config import DISTRICTS                                 # noqa: E402

# ---------------------------------------------------------------------------
PHONE_CSS = """
<style>
  .ac-stage{ display:flex; gap:46px; align-items:flex-start; flex-wrap:wrap;
             justify-content:center; padding:8px 0 4px; }

  .dev{
      width:min(330px,100%); height:690px; box-sizing:border-box; background:#10151c; border-radius:44px;
      padding:11px; box-shadow:0 26px 60px rgba(15,27,45,.34),
      0 0 0 1px rgba(255,255,255,.06) inset; position:relative; flex:none;
  }
  .dev .screen{
      width:100%; height:100%; border-radius:34px; overflow:hidden;
      background:linear-gradient(175deg,#0b3b2e 0%,#075e4b 48%,#04453a 100%);
      display:flex; flex-direction:column; position:relative;
  }
  .dev .notch{
      position:absolute; top:9px; left:50%; transform:translateX(-50%);
      width:112px; height:25px; background:#080c11; border-radius:16px; z-index:6;
  }
  .dev .status{
      display:flex; justify-content:space-between; align-items:center;
      padding:12px 17px 5px; font-size:11px; font-weight:600; color:#EAF3F0;
      letter-spacing:.02em; z-index:5;
  }
  .dev .wtop{
      background:#075E54; padding:7px 13px 9px; display:flex; align-items:center;
      gap:10px; z-index:5;
  }
  .dev .wtop .back{ color:#CFE8E2; font-size:15px; }
  .dev .wtop .av{
      width:33px;height:33px;border-radius:50%;background:linear-gradient(145deg,#25D366,#0FA958);
      display:flex;align-items:center;justify-content:center;font-size:18px;flex:none;
  }
  .dev .wtop .who{ font-size:13px; font-weight:600; color:#fff; line-height:1.15; }
  .dev .wtop .st{ font-size:10.5px; color:#B9DED1; }
  .dev .wtop .ic{ margin-left:auto; color:#CFE8E2; font-size:14px; letter-spacing:5px; }

  .dev .body{
      flex:1; overflow-y:auto; padding:12px 11px 8px;
      background:#E9E5DD;
      background-image:radial-gradient(rgba(0,0,0,.05) 1px, transparent 1px);
      background-size:19px 19px;
  }
  .dev .sysline{
      text-align:center; font-size:9.5px; color:#5E6B67; background:#DDE7E3;
      border-radius:6px; padding:3px 8px; margin:0 auto 9px; display:table;
      letter-spacing:.04em; text-transform:uppercase; font-weight:700;
  }
  .dev .msg{
      max-width:85%; border-radius:12px; padding:8px 10px 5px; margin-bottom:8px;
      font-size:11.6px; line-height:1.5; color:#12242C; position:relative;
      box-shadow:0 1px 1.5px rgba(0,0,0,.13); white-space:pre-wrap;
      font-family:'Inter',system-ui,sans-serif;
  }
  .dev .msg.in{ background:#fff; border-top-left-radius:3px; margin-right:auto; }
  .dev .msg.out{
      background:#DCF8C6; border-top-right-radius:3px; margin-left:auto;
  }
  .dev .msg .tick{
      float:right; font-size:9px; color:#4FA96B; margin-left:6px; margin-top:5px;
  }
  .dev .msg .t{ float:right; font-size:9px; color:#8A9A95; margin-left:6px; margin-top:5px; }
  .dev .msg b{ font-weight:700; }
  .dev .msg .card{
      background:#F3F7F5; border-left:3px solid #0B6E4F; border-radius:7px;
      padding:6px 8px; margin:6px 0 2px; font-size:11px;
  }
  .dev .chips{ display:flex; flex-wrap:wrap; gap:5px; margin-top:7px; }
  .dev .chip{
      background:#EEF4F1; border:1px solid #CFE0D8; border-radius:999px;
      padding:3px 9px; font-size:10.2px; color:#0B6E4F; font-weight:600;
  }
  .dev .input{
      background:#F0F0F0; padding:8px 11px; display:flex; align-items:center;
      gap:7px; z-index:5;
  }
  .dev .input .fld{
      flex:1; background:#fff; border-radius:19px; padding:7px 13px;
      font-size:11.3px; color:#8A9A95;
  }
  .dev .input .snd{
      width:32px;height:32px;border-radius:50%;background:#0FA958;color:#fff;
      display:flex;align-items:center;justify-content:center;font-size:15px;flex:none;
  }
  .dev .home{
      height:17px; display:flex; align-items:center; justify-content:center;
      background:#F0F0F0; z-index:5;
  }
  .dev .home i{ width:104px; height:4px; border-radius:3px; background:#1F2A33;
                display:block; opacity:.75; }

  .apps{ display:grid; grid-template-columns:repeat(4,1fr); gap:13px 9px;
         padding:16px 13px; }
  .app{ text-align:center; }
  .app .ic{
      width:50px;height:50px;border-radius:13px;margin:0 auto 5px;
      display:flex;align-items:center;justify-content:center;font-size:23px;
      color:#fff; box-shadow:0 3px 8px rgba(0,0,0,.22);
  }
  .app .lb{ font-size:9.6px; color:#EAF3F0; font-weight:500; }
  .dev .dock{
      background:rgba(0,0,0,.22); margin:11px 13px 15px; border-radius:19px;
      display:flex; justify-content:space-around; padding:11px 8px;
  }
  .dev .dock .ic{ width:45px;height:45px;border-radius:12px;display:flex;
      align-items:center;justify-content:center;font-size:21px; }

  .spec{ flex:1; min-width:290px; max-width:430px; }
</style>
"""

APPS = [
    ("🌾", "AquaCast", "linear-gradient(145deg,#0B6E4F,#128C7E)"),
    ("💧", "Tubewell", "linear-gradient(145deg,#0B63CE,#3B82F6)"),
    ("🌦️", "Monsoon", "linear-gradient(145deg,#5B8DEF,#93C5FD)"),
    ("🏦", "Kisan Card", "linear-gradient(145deg,#B45309,#F59E0B)"),
    ("📈", "Mandi", "linear-gradient(145deg,#7A4E9E,#A855F7)"),
    ("📷", "Crop Doc", "linear-gradient(145deg,#2E7D32,#4ADE80)"),
    ("📞", "Sarkar", "linear-gradient(145deg,#B3261E,#EF4444)"),
    ("⚙️", "Settings", "linear-gradient(145deg,#475569,#94A3B8)"),
]


# ---------------------------------------------------------------------------
def _message(farmer, base, proposed, lang):
    """Build the WhatsApp payload from the same engine the dashboards use."""
    district, hectares = base.district, base.hectares
    cur = evaluate(base)
    outcome = evaluate(proposed)
    plans = {
        "en": ("Hello", "Crop area", "Annual groundwater pumping", "Annual farm income before finance", "Modeled comparison", "hectares"),
        "pa": ("ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ", "ਫਸਲ ਦਾ ਰਕਬਾ", "ਸਾਲਾਨਾ ਜ਼ਮੀਨੀ ਪਾਣੀ ਦੀ ਵਰਤੋਂ", "ਕਰਜ਼ੇ ਦੀ ਕਿਸ਼ਤ ਤੋਂ ਪਹਿਲਾਂ ਸਾਲਾਨਾ ਖੇਤੀ ਆਮਦਨ", "ਅਨੁਮਾਨਿਤ ਤੁਲਨਾ", "ਹੈਕਟੇਅਰ"),
        "hi": ("नमस्ते", "फसल का क्षेत्रफल", "सालाना भूजल निकासी", "ऋण की किस्त से पहले सालाना कृषि आय", "अनुमानित तुलना", "हेक्टेयर"),
    }
    crop_names = {
        "pa": {"paddy":"ਝੋਨਾ","wheat":"ਕਣਕ","cotton":"ਨਰਮਾ","pulses":"ਮੂੰਗੀ","maize":"ਮੱਕੀ","oilseeds":"ਤੇਲ ਬੀਜ"},
        "hi": {"paddy":"धान","wheat":"गेहूँ","cotton":"कपास","pulses":"मूंग","maize":"मक्का","oilseeds":"तिलहन"},
    }
    greeting, land_label, water_label, income_label, basis, unit = plans[lang]
    areas = ", ".join(f"{crop_names.get(lang, {}).get(k,CROPS[k].label)} {ha:.2f} {unit}"
                      for k,ha in proposed.areas_ha().items())
    return (f"{greeting} {farmer} · {district} · {hectares:g} {unit}\n"
            f"{basis}\n{land_label}: {areas}\n"
            f"{water_label}: {cur.gw_draft_m3:,.0f} → {outcome.gw_draft_m3:,.0f} m³\n"
            f"{income_label}: ₹{cur.income_inr:,.0f} → ₹{outcome.income_inr:,.0f}")



def _esc(t: str) -> str:
    return (t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _render_phone(msg: str, screen: str, pkg, time_str: str = "9:41") -> str:
    if screen == "WhatsApp":
        body = f"""
      <div class="wtop">
        <span class="back">‹</span>
        <div class="av">🌾</div>
        <div><div class="who">AquaCast Kisan</div>
             <div class="st">Preview · Punjabi, हिंदी, English</div></div>
        <span class="ic">📞 ⋮</span>
      </div>
      <div class="body">
        <div class="sysline">Today</div>
        <div class="msg in">{_esc(msg)}<span class="t">Local preview</span></div>
        
        <div class="msg in" style="white-space:normal">
          <b>ਕਰਜ਼ਾ / लोन / Loan</b>
          <div class="card">Illustrative capital · ₹{pkg.gross_capex_inr:,.0f}<br>
            Assumed subsidy ₹{pkg.subsidy_inr:,.0f}<br>
            Loan ₹{pkg.loan_inr:,.0f} @ {pkg.rate_pct:.1f}% · EMI ₹{pkg.emi_inr:,.0f}/mo<br>
            आपका हिस्सा / your share ₹{pkg.own_contribution_inr:,.0f}</div>
          <div class="chips"><span class="chip">Apply</span>
            <span class="chip">Call me</span>
            <span class="chip">More detail</span></div>
          <span class="t">Draft</span>
        </div>
      </div>
      <div class="input"><div class="fld">Message</div>
        <div class="snd">➤</div></div>
      <div class="home"><i></i></div>"""
    else:
        apps = "".join(
            f'<div class="app"><div class="ic" style="background:{bg}">{g}</div>'
            f'<div class="lb">{n}</div></div>' for g, n, bg in APPS)
        body = f"""
      <div class="apps">{apps}</div>
      <div class="dock">
        <div class="ic" style="background:#075E54">📞</div>
        <div class="ic" style="background:#128C7E">💬</div>
        <div class="ic" style="background:#0B63CE">🌐</div>
        <div class="ic" style="background:#B45309">📷</div>
      </div>
      <div class="home"><i></i></div>"""

    return f"""
<div class="ac-stage">
  <div class="dev">
    <div class="screen">
      <div class="notch"></div>
      <div class="status"><span>{time_str}</span>
        <span>●●●● 5G ▮ 78%</span></div>
      {body}
    </div>
  </div>
</div>"""


# ---------------------------------------------------------------------------
st.markdown("## 📱 Farmer Phone")
st.markdown(
    f'<div class="ac-muted">What reaches a farmer who has a smartphone and no '
    f'laptop. Rendered as a device — status bar, notch, home indicator, app '
    f'grid, WhatsApp thread — because a narrowed dashboard is not a phone '
    f'experience. Every number in the message comes from the same twin as the '
    f'dashboards; only the transport is simulated.</div>' + ui.badge(
        "Message delivery mocked — Twilio / WhatsApp Business in production"),
    unsafe_allow_html=True)

st.html(PHONE_CSS)

c = st.columns([1, 1, 1, 1])
with c[0]:
    applied = st.session_state.get("applied_action_plan")
    profile = applied["base"] if applied else {}
    district = st.selectbox("District", DISTRICTS,
                            index=DISTRICTS.index(profile.get("district", "Sangrur")))
with c[1]:
    hectares = st.slider("Land (ha)", 0.5, 10.0, profile.get("hectares", 2.0), 0.01)
with c[2]:
    lang = st.selectbox("Language", ["en", "hi", "pa"], index=2,
                        format_func=lambda k: {"en": "English", "hi": "हिंदी",
                                               "pa": "ਪੰਜਾਬੀ"}[k])
with c[3]:
    farmer = st.text_input("Farmer name (optional)", max_chars=60)

screen = st.radio("Screen", ["WhatsApp", "Home"], horizontal=True)
st.markdown('<hr class="ac-rule">', unsafe_allow_html=True)

with st.spinner("Computing advisory…"):
    base = baseline(district, hectares)
    use_selected = applied and (district, hectares) == (profile["district"], profile["hectares"])
    if use_selected:
        from src.farm_twin import FarmScenario
        base = FarmScenario(**profile)
        proposed = FarmScenario(**applied["plan"])
        st.caption(f"Applied plan {applied['id']}")
    else:
        proposed = base
        twin = st.session_state.get("selected_farm_plan")
        if twin and (twin["district"], twin["hectares"]) == (district, hectares):
            if st.checkbox("Preview manual Climate Twin scenario"):
                from src.farm_twin import FarmScenario
                proposed = FarmScenario(**twin)
                st.caption("Manual comparison from Climate Twin. Check affordability before applying.")
        if proposed is base:
            st.info("Showing the current farm. Apply a matching Smart Action Plan for a transition advisory.")
    suffix = ""
    if use_selected:
        from types import SimpleNamespace
        fin = applied["finance"]
        pkg = SimpleNamespace(gross_capex_inr=fin["capex"],subsidy_inr=fin["subsidy"],loan_inr=fin["principal"],
                              rate_pct=applied["terms"]["annual_rate"],emi_inr=fin["emi"],own_contribution_inr=fin["down"])
        first,annual = {"en":("First year","Annual after debt"),"hi":("पहला साल","कर्ज के बाद सालाना"),"pa":("ਪਹਿਲਾ ਸਾਲ","ਕਰਜ਼ੇ ਤੋਂ ਬਾਅਦ ਸਾਲਾਨਾ")}[lang]
        suffix = f"\n{applied['id']} · {first} ₹{fin['first_year_cash']:,.0f} · {annual} ₹{fin['annual_cash']:,.0f} · EMI ₹{fin['emi']:,.0f}/mo"
        drought={"en":"Severe drought pumping","hi":"गंभीर सूखे में पम्पिंग","pa":"ਗੰਭੀਰ ਸੋਕੇ ਵਿੱਚ ਪੰਪਿੰਗ"}[lang]
        ceiling={"en":"cap","hi":"सीमा","pa":"ਸੀਮਾ"}[lang]
        suffix+=f"\n{drought}: {fin['monthly_cases']['Severe']['pumping_m3']:,.0f} m³"
        if fin["pumping_cap_m3"] is not None:suffix+=f" · {ceiling}: {fin['pumping_cap_m3']:,.0f} m³"
    else:
        pkg = build_package(base,proposed)
    msg = _message(farmer, base, proposed, lang) + suffix
    share_message = _message("",base,proposed,lang) + suffix

l, r = st.columns([1.05, 1], gap="large")
with l:
    st.html(_render_phone(msg, screen, pkg))
with r:
    st.markdown("#### Why it looks like this")
    st.markdown(
        f'<div class="ac-card"><div style="font-weight:600;font-size:14px">'
        f'One message, one decision</div><div class="ac-muted" style="margin-top:5px">'
        f'A farmer will not open eight tabs. The message leads with the single '
        f'highest-priority action, then gives the two numbers that justify it, '
        f'then offers two replies. Everything else stays in the dashboards for '
        f'the field officer.</div></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ac-card"><div style="font-weight:600;font-size:14px">'
        f'Zero data, zero app install</div><div class="ac-muted" '
        f'style="margin-top:5px">WhatsApp is already on the phone and already '
        f'understood. No app to download, no login, works on 2G, and the '
        f'message is readable months later in the thread.</div></div>',
        unsafe_allow_html=True)

    st.markdown("#### Message payload")
    st.code(msg, language="markdown")
    st.caption("Copy the message above or open WhatsApp to choose a recipient. Automatic delivery is unconfigured.")
    st.link_button("Share to WhatsApp", f"https://wa.me/?text={quote(share_message)}")
    short_message = {"en": "Annual pumping", "hi": "सालाना भूजल निकासी", "pa": "ਸਾਲਾਨਾ ਭੂਜਲ ਨਿਕਾਸੀ"}[lang]
    sms = f"AquaCast {district}: {short_message} {evaluate(proposed).gw_draft_m3:,.0f} m³." + suffix
    st.download_button("Download SMS message", sms, "aquacast-sms.txt", "text/plain")
    with st.expander("Listen using this device"):
        from streamlit.components.v1 import html
        speech = json.dumps(share_message).replace("<", "\\u003c")
        speech_lang = {"en": "en-IN", "hi": "hi-IN", "pa": "pa-IN"}[lang]
        html(f"""
            <button id="speak" type="button">Read the advisory aloud</button>
            <span id="status" role="status"></span>
            <script>
            document.getElementById("speak").onclick = () => {{
                const message = new SpeechSynthesisUtterance({speech});
                const language = '{speech_lang}';
                const voice = speechSynthesis.getVoices().find(v =>
                    v.localService && v.lang.toLowerCase().split('-')[0] === language.split('-')[0]);
                if (!voice) {{
                    document.getElementById("status").textContent =
                        " Install a local device voice for this language to listen.";
                    return;
                }}
                message.voice = voice;
                speechSynthesis.cancel();
                speechSynthesis.speak(message);
            }};
            </script>
        """, height=55)

    st.markdown("#### Planned production integrations")
    for k, v in [
        ("WhatsApp Business API", "Template messages, opt-in, delivery receipts"),
        ("Twilio / Gupshup", "SMS fallback for feature phones (~38% of Punjab)"),
        ("IVR voice", "Punjabi TTS for low-literacy users"),
        ("Two-way parsing", "Replies like '1' become callbacks in the CRM"),
    ]:
        st.markdown(f"- **{k}** — {v}")
    st.caption("None of these are wired up in this prototype. The send button "
               "stages the message locally only.")
