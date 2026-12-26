import math
import streamlit as st
import pandas as pd

st.set_page_config(page_title="FOOTBALL AI PRO", page_icon="⚽", layout="wide")

def poisson(k, lam):
    return math.exp(-lam) * (lam ** k) / math.factorial(k)

def probabilities(home_xg, away_xg, max_goals=10):
    p_home = p_draw = p_away = 0.0
    p_over25 = p_btts = 0.0
    matrix = []
    for h in range(max_goals + 1):
        row = []
        ph = poisson(h, home_xg)
        for a in range(max_goals + 1):
            pa = poisson(a, away_xg)
            p = ph * pa
            row.append(p)
            if h > a: p_home += p
            elif h == a: p_draw += p
            else: p_away += p
            if h + a >= 3: p_over25 += p
            if h > 0 and a > 0: p_btts += p
        matrix.append(row)
    return {
        "Home win": p_home,
        "Draw": p_draw,
        "Away win": p_away,
        "Over 2.5": p_over25,
        "BTTS Yes": p_btts,
    }, matrix

st.title("⚽ FOOTBALL AI PRO")
st.caption("Football prediction & value analysis · Starter edition · Paper mode")

st.info(
    "Αυτή είναι η πρώτη έκδοση: χρησιμοποιεί ανεξάρτητο μοντέλο Poisson με "
    "χειροκίνητες εκτιμήσεις xG. Δεν είναι ακόμη εκπαιδευμένο Machine Learning "
    "και δεν λαμβάνει live δεδομένα."
)

left, right = st.columns(2)
with left:
    st.subheader("1. Match")
    home = st.text_input("Home team", "Arsenal")
    away = st.text_input("Away team", "Chelsea")
    home_xg = st.slider("Home expected goals (xG)", 0.1, 4.0, 1.75, 0.05)
    away_xg = st.slider("Away expected goals (xG)", 0.1, 4.0, 1.10, 0.05)

with right:
    st.subheader("2. Bookmaker odds")
    odds_home = st.number_input("Home win odds", min_value=1.01, value=1.90, step=0.01)
    odds_draw = st.number_input("Draw odds", min_value=1.01, value=3.60, step=0.01)
    odds_away = st.number_input("Away win odds", min_value=1.01, value=4.20, step=0.01)

probs, matrix = probabilities(home_xg, away_xg)
st.divider()
st.subheader(f"3. Model output · {home} vs {away}")

cols = st.columns(5)
for col, (name, p) in zip(cols, probs.items()):
    col.metric(name, f"{p*100:.1f}%", f"Fair odds {1/p:.2f}" if p > 0 else "—")

st.subheader("4. Value analysis · 1X2")
market_odds = {"Home win": odds_home, "Draw": odds_draw, "Away win": odds_away}
rows = []
for market, odds in market_odds.items():
    p = probs[market]
    implied = 1 / odds
    ev = p * odds - 1
    rows.append({
        "Market": market,
        "AI probability": f"{p*100:.2f}%",
        "Bookmaker odds": f"{odds:.2f}",
        "Raw implied probability": f"{implied*100:.2f}%",
        "Expected value": f"{ev*100:+.2f}%",
        "Paper signal": "Positive EV — review" if ev > 0 else "No positive EV"
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.caption(
    "EV = (AI probability × decimal odds) − 1. Το θετικό EV δεν εγγυάται κέρδος. "
    "Οι πιθανότητες είναι ενδεικτικές και δεν έχουν ακόμη βαθμονομηθεί ή "
    "επαληθευτεί σε ιστορικό δείγμα."
)

with st.expander("Show score probability matrix"):
    st.caption("Rows = home goals · Columns = away goals. Values are model probabilities.")
    df = pd.DataFrame(
        [[f"{v*100:.2f}%" for v in row] for row in matrix],
        index=[f"{i} home goals" for i in range(len(matrix))],
        columns=[f"{i} away goals" for i in range(len(matrix[0]))]
    )
    st.dataframe(df, use_container_width=True)

st.divider()
st.subheader("5. Development roadmap")
st.write("✅ Dashboard shell and Poisson baseline")
st.write("⬜ Free historical match data")
st.write("⬜ Backtesting and probability calibration")
st.write("⬜ Machine-learning models")
st.write("⬜ Live match feed and live odds")
st.write("⬜ Prediction history and performance reports")
