import math
from datetime import date
from functools import reduce

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="FOOTBALL AI PRO", page_icon="⚽", layout="wide")

CURRENT_YEAR = date.today().year
START_YEAR = CURRENT_YEAR if date.today().month >= 7 else CURRENT_YEAR - 1
SEASON = f"{START_YEAR}-{str(START_YEAR + 1)[-2:]}"
DATA_URL = f"https://raw.githubusercontent.com/openfootball/football.json/master/{SEASON}/en.1.json"

@st.cache_data(ttl=1800, show_spinner=False)
def load_matches(url):
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("matches", [])
    clean = []
    for item in rows:
        try:
            match_date = date.fromisoformat(item["date"])
            score = item.get("score")
            goals = None
            if isinstance(score, dict):
                ft = score.get("ft")
                if isinstance(ft, list) and len(ft) == 2:
                    goals = (int(ft[0]), int(ft[1]))
            elif isinstance(score, list) and len(score) == 2:
                goals = (int(score[0]), int(score[1]))
            clean.append({
                "date": match_date,
                "time": item.get("time", ""),
                "round": item.get("round", ""),
                "home": item.get("team1", "Unknown"),
                "away": item.get("team2", "Unknown"),
                "hg": goals[0] if goals else None,
                "ag": goals[1] if goals else None,
            })
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(clean), payload.get("name", f"Premier League {SEASON}")

def poisson_probs(lam, max_goals=10):
    probs = [math.exp(-lam)]
    for k in range(1, max_goals + 1):
        probs.append(probs[-1] * lam / k)
    total = sum(probs)
    return [p / total for p in probs]

def estimate_team_rates(matches, home, away):
    played = matches.dropna(subset=["hg", "ag"]).copy()
    if played.empty:
        return 1.45, 1.20, 0
    league_home = max(0.2, played["hg"].mean())
    league_away = max(0.2, played["ag"].mean())

    def team_stats(team):
        home_rows = played[played.home == team]
        away_rows = played[played.away == team]
        scored = home_rows.hg.sum() + away_rows.ag.sum()
        conceded = home_rows.ag.sum() + away_rows.hg.sum()
        games = len(home_rows) + len(away_rows)
        # Shrink early-season estimates toward league averages.
        attack = (scored + 5 * ((league_home + league_away) / 2)) / (games + 5)
        defence = (conceded + 5 * ((league_home + league_away) / 2)) / (games + 5)
        return attack, defence, games

    ha, hd, hn = team_stats(home)
    aa, ad, an = team_stats(away)
    # League-relative attack and concession factors, with a modest home edge.
    avg = max(0.2, (league_home + league_away) / 2)
    home_xg = league_home * (ha / avg) * (ad / avg)
    away_xg = league_away * (aa / avg) * (hd / avg)
    return min(3.5, max(0.25, home_xg)), min(3.5, max(0.25, away_xg)), min(hn, an)

def calculate(home_xg, away_xg):
    hp = poisson_probs(home_xg)
    ap = poisson_probs(away_xg)
    matrix = [[h*a for a in ap] for h in hp]
    p_home = sum(matrix[h][a] for h in range(len(hp)) for a in range(len(ap)) if h > a)
    p_draw = sum(matrix[h][a] for h in range(len(hp)) for a in range(len(ap)) if h == a)
    p_away = max(0.0, 1 - p_home - p_draw)
    p_over = {}
    for line in (1.5, 2.5, 3.5):
        p_over[line] = sum(matrix[h][a] for h in range(len(hp)) for a in range(len(ap)) if h+a > line)
    p_btts = sum(matrix[h][a] for h in range(1, len(hp)) for a in range(1, len(ap)))
    return p_home, p_draw, p_away, p_over, p_btts, matrix

def pct(x):
    return f"{100*x:.1f}%"

st.title("⚽ FOOTBALL AI PRO")
st.caption("Premier League · Automatic fixtures · Poisson baseline · Paper mode")
st.info("Starter v2: fixtures and completed results are fetched from OpenFootball. Probabilities are experimental estimates based on goals scored/conceded, not trained ML or xG. No live odds, lineups or injury feed.")

with st.sidebar:
    st.header("Ρυθμίσεις")
    st.write(f"Σεζόν δεδομένων: **{SEASON}**")
    st.write("Πηγή: OpenFootball (δημόσια δεδομένα)")
    if st.button("Ανανέωση δεδομένων"):
        load_matches.clear()
        st.rerun()
    show_all = st.checkbox("Εμφάνιση όλων των αγώνων της σεζόν", value=False)

try:
    with st.spinner("Φόρτωση προγράμματος και αποτελεσμάτων..."):
        matches, season_name = load_matches(DATA_URL)
except Exception as exc:
    st.error("Δεν ήταν δυνατή η λήψη των δεδομένων αυτή τη στιγμή.")
    st.caption(f"Τεχνική λεπτομέρεια: {exc}")
    st.markdown(f"[Άνοιγμα αρχείου δεδομένων]({DATA_URL})")
    st.stop()

today = date.today()
played = matches.dropna(subset=["hg", "ag"]).copy()
upcoming = matches[matches.hg.isna()].copy()

upcoming = upcoming.sort_values(["date", "time"])
if not show_all:
    upcoming = upcoming[upcoming.date >= today]

st.subheader(season_name)
c1, c2, c3 = st.columns(3)

c1.metric("Αγώνες στη βάση", len(matches))
c2.metric("Ολοκληρωμένοι", len(played))
c3.metric("Προγραμματισμένοι", len(matches[matches.hg.isna()]))

if upcoming.empty:
    st.warning("Δεν βρέθηκαν μελλοντικοί αγώνες στη διαθέσιμη πηγή. Δοκίμασε «Εμφάνιση όλων των αγώνων της σεζόν» ή «Ανανέωση δεδομένων».")
else:
    rows = []
    for _, m in upcoming.iterrows():
        hx, ax, n = estimate_team_rates(matches[matches.date < m.date], m.home, m.away)
        st.write(f"DEBUG xG: {hx:.6f} – {ax:.6f}")
        ph, pd_, pa, overs, btts, _ = calculate(hx, ax)
        rows.append({
            "Ημερομηνία": m.date.strftime("%d/%m/%Y"),
        
            "Ώρα": m.time or "—",
            "Αγωνιστική": m["round"],
            "Αγώνας": f'{m.home} – {m.away}',
            "1": pct(ph), "X": pct(pd_), "2": pct(pa),
            "Over 2.5": pct(overs[2.5]), "BTTS Ναι": pct(btts),
            "xG μοντέλου": f"{hx:.2f} – {ax:.2f}",
        })
    prediction_df = pd.DataFrame(rows)
    st.subheader("Αυτόματες προβλέψεις επόμενων αγώνων")
    st.dataframe(prediction_df, use_container_width=True, hide_index=True)

    st.subheader("Αναλυτική ανάλυση αγώνα")
    labels = [f'{m.date.strftime("%d/%m/%Y")} · {m.home} – {m.away}' for _, m in upcoming.iterrows()]
    chosen = st.selectbox("Επίλεξε αγώνα", labels)
    idx = labels.index(chosen)
    m = upcoming.iloc[idx]
    prior = matches[matches.date < m.date]
    hx, ax, sample_games = estimate_team_rates(prior, m.home, m.away)
    ph, pdraw, pa, overs, btts, matrix = calculate(hx, ax)
    st.caption(f"{m['round']} · {m.date.strftime('%d/%m/%Y')} {m.time or ''} · Ιστορικό δείγμα ομάδων: {sample_games} αγώνες η καθεμία (μέγιστο κοινό πλήθος).")
    a, b = st.columns(2)
    a.metric(m.home, f"{hx:.2f} αναμενόμενα γκολ")
    b.metric(m.away, f"{ax:.2f} αναμενόμενα γκολ")
    st.markdown("**Πιθανότητες 1X2**")
    p1, px, p2 = st.columns(3)
    p1.metric("1 · Γηπεδούχος", pct(ph), f"Fair odds {1/ph:.2f}" if ph else "—")
    px.metric("X · Ισοπαλία", pct(pdraw), f"Fair odds {1/pdraw:.2f}" if pdraw else "—")
    p2.metric("2 · Φιλοξενούμενος", pct(pa), f"Fair odds {1/pa:.2f}" if pa else "—")
    st.markdown("**Γκολ και BTTS**")
    goal_rows = []
    for line in (1.5, 2.5, 3.5):
        prob = overs[line]
        goal_rows.append({"Αγορά": f"Over {line}", "Πιθανότητα": pct(prob), "Fair odds": f"{1/prob:.2f}" if prob else "—"})
        goal_rows.append({"Αγορά": f"Under {line}", "Πιθανότητα": pct(1-prob), "Fair odds": f"{1/(1-prob):.2f}" if prob < 1 else "—"})
    goal_rows.extend([
        {"Αγορά": "BTTS Ναι", "Πιθανότητα": pct(btts), "Fair odds": f"{1/btts:.2f}" if btts else "—"},
        {"Αγορά": "BTTS Όχι", "Πιθανότητα": pct(1-btts), "Fair odds": f"{1/(1-btts):.2f}" if btts < 1 else "—"},
    ])
    st.dataframe(pd.DataFrame(goal_rows), use_container_width=True, hide_index=True)
    st.markdown("**Προαιρετική σύγκριση με αποδόσεις αγοράς**")
    st.caption("Συμπλήρωσε χειροκίνητα τις δεκαδικές αποδόσεις. Το EV είναι ενδεικτικό και δεν αποτελεί σύσταση στοιχηματισμού.")
    odds_cols = st.columns(3)
    o1 = odds_cols[0].number_input("Απόδοση 1", min_value=1.01, value=2.00, step=0.05)
    ox = odds_cols[1].number_input("Απόδοση X", min_value=1.01, value=3.30, step=0.05)
    o2 = odds_cols[2].number_input("Απόδοση 2", min_value=1.01, value=3.50, step=0.05)
    evs = [(ph, o1), (pdraw, ox), (pa, o2)]
    ev_df = pd.DataFrame([{"Αγορά": name, "Πιθανότητα μοντέλου": pct(prob), "Απόδοση": odd, "EV": f"{(prob*odd-1)*100:.1f}%"} for name, (prob, odd) in zip(["1","X","2"], evs)])
    st.dataframe(ev_df, use_container_width=True, hide_index=True)

st.divider()
st.caption("Προειδοποίηση: Οι προβλέψεις είναι πειραματικές, βασίζονται σε γκολ και περιορισμένα δεδομένα. Δεν είναι εγγυημένες, δεν αποτελούν οικονομική ή στοιχηματική συμβουλή και πρέπει να αξιολογηθούν με ιστορικό backtesting πριν χρησιμοποιηθούν για οποιαδήποτε απόφαση.")
