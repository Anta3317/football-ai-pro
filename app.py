import math
from datetime import date
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="FOOTBALL AI PRO", page_icon="⚽", layout="wide")

CURRENT_YEAR = date.today().year
START_YEAR = CURRENT_YEAR if date.today().month >= 7 else CURRENT_YEAR - 1
CURRENT_SEASON = f"{START_YEAR}-{str(START_YEAR + 1)[-2:]}"
HISTORY_START = max(2018, START_YEAR - 4)
SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(HISTORY_START, START_YEAR + 1)]


@st.cache_data(ttl=1800, show_spinner=False)
def load_all_matches(seasons):
    frames = []
    errors = []
    for season in seasons:
        url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            payload = response.json()
            clean = []
            for item in payload.get("matches", []):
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
                        "season": season,
                    })
                except (KeyError, TypeError, ValueError):
                    continue
            if clean:
                frames.append(pd.DataFrame(clean))
            else:
                errors.append(season)
        except Exception:
            errors.append(season)

    if not frames:
        raise RuntimeError("Δεν ήταν δυνατή η φόρτωση ιστορικών δεδομένων.")
    all_matches = pd.concat(frames, ignore_index=True)
    all_matches = all_matches.drop_duplicates(
        subset=["date", "home", "away"], keep="last"
    )
    return all_matches.sort_values(["date", "time"]).reset_index(drop=True), errors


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
    league_avg = max(0.2, (league_home + league_away) / 2)

    def team_stats(team):
        home_rows = played[played.home == team]
        away_rows = played[played.away == team]
        scored = home_rows.hg.sum() + away_rows.ag.sum()
        conceded = home_rows.ag.sum() + away_rows.hg.sum()
        games = len(home_rows) + len(away_rows)
        prior_avg = (league_home + league_away) / 2
        attack = (scored + 5 * prior_avg) / (games + 5)
        defence = (conceded + 5 * prior_avg) / (games + 5)
        return attack, defence, games

    ha, hd, hn = team_stats(home)
    aa, ad, an = team_stats(away)

    home_xg = league_home * (ha / league_avg) * (ad / league_avg)
    away_xg = league_away * (aa / league_avg) * (hd / league_avg)
    return min(3.5, max(0.25, home_xg)), min(3.5, max(0.25, away_xg)), min(hn, an)


def calculate(home_xg, away_xg):
    hp = poisson_probs(home_xg)
    ap = poisson_probs(away_xg)
    matrix = [[h * a for a in ap] for h in hp]
    p_home = sum(matrix[h][a] for h in range(len(hp)) for a in range(len(ap)) if h > a)
    p_draw = sum(matrix[h][a] for h in range(len(hp)) for a in range(len(ap)) if h == a)
    p_away = max(0.0, 1 - p_home - p_draw)
    p_over = {}
    for line in (1.5, 2.5, 3.5):
        p_over[line] = sum(
            matrix[h][a] for h in range(len(hp)) for a in range(len(ap))
            if h + a > line
        )
    p_btts = sum(
        matrix[h][a] for h in range(1, len(hp)) for a in range(1, len(ap))
    )
    return p_home, p_draw, p_away, p_over, p_btts, matrix


def pct(x):
    return f"{100 * x:.1f}%"


@st.cache_data(ttl=1800, show_spinner=False)
def run_backtest(matches, minimum_team_games=3):
    played = matches.dropna(subset=["hg", "ag"]).sort_values("date").copy()
    records = []

    for _, match in played.iterrows():
        # Strict chronological split: only matches before this match date are used.
        prior = played[played.date < match.date]
        hx, ax, sample = estimate_team_rates(prior, match.home, match.away)
        if sample < minimum_team_games:
            continue

        p_home, p_draw, p_away, _, _, _ = calculate(hx, ax)
        probs = [p_home, p_draw, p_away]
        actual = 0 if match.hg > match.ag else (1 if match.hg == match.ag else 2)
        predicted = max(range(3), key=lambda i: probs[i])
        actual_vector = [0, 0, 0]
        actual_vector[actual] = 1

        brier = sum((probs[i] - actual_vector[i]) ** 2 for i in range(3)) / 3
        log_loss = -math.log(max(1e-12, probs[actual]))

        records.append({
            "date": match.date,
            "home": match.home,
            "away": match.away,
            "score": f"{int(match.hg)}-{int(match.ag)}",
            "prediction": ["1", "X", "2"][predicted],
            "actual": ["1", "X", "2"][actual],
            "correct": predicted == actual,
            "brier": brier,
            "log_loss": log_loss,
        })

    return pd.DataFrame(records)


st.title("⚽ FOOTBALL AI PRO")
st.caption("Premier League · Multi-season data · Poisson baseline · Paper mode")
st.info(
    "Πειραματικό μοντέλο Poisson με ιστορικά αποτελέσματα. "
    "Δεν είναι εκπαιδευμένο ML, δεν χρησιμοποιεί live αποδόσεις/ενδεκάδες/τραυματισμούς "
    "και δεν εγγυάται αποτελέσματα."
)

with st.sidebar:
    st.header("Ρυθμίσεις")
    st.write(f"Τρέχουσα σεζόν: **{CURRENT_SEASON}**")
    st.write(f"Ιστορικό εύρος: **{SEASONS[0]} έως {SEASONS[-1]}**")
    if st.button("Ανανέωση δεδομένων"):
        load_all_matches.clear()
        run_backtest.clear()
        st.rerun()
    show_all = st.checkbox("Εμφάνιση όλων των αγώνων της τρέχουσας σεζόν", value=False)

try:
    with st.spinner("Φόρτωση πολλών σεζόν και αποτελεσμάτων..."):
        matches, missing_seasons = load_all_matches(SEASONS)
except Exception as exc:
    st.error("Δεν ήταν δυνατή η λήψη των δεδομένων.")
    st.caption(f"Τεχνική λεπτομέρεια: {exc}")
    st.stop()

today = date.today()
played = matches.dropna(subset=["hg", "ag"]).copy()
current_matches = matches[matches.season == CURRENT_SEASON].copy()
upcoming = current_matches[current_matches.hg.isna()].copy()
upcoming = upcoming.sort_values(["date", "time"])
if not show_all:
    upcoming = upcoming[upcoming.date >= today]

st.subheader("Βάση δεδομένων")
c1, c2, c3 = st.columns(3)
c1.metric("Αγώνες συνολικά", len(matches))
c2.metric("Ολοκληρωμένοι", len(played))
c3.metric("Προγραμματισμένοι τρέχουσας σεζόν", len(upcoming))

if missing_seasons:
    st.caption("Δεν ήταν διαθέσιμες οι σεζόν: " + ", ".join(missing_seasons))

st.divider()
st.header("Ιστορικός έλεγχος (Backtesting)")
st.caption(
    "Κάθε παλιός αγώνας προβλέπεται χρησιμοποιώντας μόνο αγώνες που είχαν γίνει "
    "πριν από την ημερομηνία του. Αγώνες της ίδιας ημερομηνίας δεν χρησιμοποιούνται."
)

with st.spinner("Έλεγχος παλιών αγώνων..."):
    backtest = run_backtest(matches)

if backtest.empty:
    st.warning("Δεν υπάρχουν αρκετά ιστορικά δεδομένα για backtesting.")
else:
    accuracy = backtest["correct"].mean()
    mean_brier = backtest["brier"].mean()
    mean_logloss = backtest["log_loss"].mean()
    b1, b2, b3 = st.columns(3)
    b1.metric("Αγώνες που ελέγχθηκαν", len(backtest))
    b2.metric("Επιτυχία σημείου 1X2", pct(accuracy))
    b3.metric("Μέσο Brier Score", f"{mean_brier:.4f}")
    st.metric("Μέσο Log Loss", f"{mean_logloss:.4f}")
    st.caption(
        "Για Brier Score και Log Loss, όσο χαμηλότερα τόσο καλύτερα. "
        "Η απλή επιτυχία 1X2 δεν αρκεί από μόνη της για να κρίνει την ποιότητα "
        "των πιθανοτήτων."
    )

    by_outcome = (
        backtest.groupby("actual")
        .agg(Αγώνες=("correct", "size"), Επιτυχία=("correct", "mean"))
        .reindex(["1", "X", "2"])
        .reset_index()
        .rename(columns={"actual": "Πραγματικό αποτέλεσμα"})
    )
    by_outcome["Επιτυχία"] = by_outcome["Επιτυχία"].apply(pct)
    st.subheader("Απόδοση ανά πραγματικό αποτέλεσμα")
    st.dataframe(by_outcome, use_container_width=True, hide_index=True)

    st.subheader("Πρόσφατοι αγώνες του ιστορικού ελέγχου")
    recent = backtest.sort_values("date", ascending=False).head(20).copy()
    recent["Ημερομηνία"] = recent["date"].apply(lambda d: d.strftime("%d/%m/%Y"))
    recent = recent[["Ημερομηνία", "home", "away", "score", "prediction", "actual", "correct"]]
    recent.columns = ["Ημερομηνία", "Γηπεδούχος", "Φιλοξενούμενος", "Σκορ", "Πρόβλεψη", "Αποτέλεσμα", "Σωστό"]
    st.dataframe(recent, use_container_width=True, hide_index=True)

st.divider()
st.header("Αυτόματες προβλέψεις επόμενων αγώνων")

if upcoming.empty:
    st.warning(
        "Δεν βρέθηκαν μελλοντικοί αγώνες στην τρέχουσα σεζόν. "
        "Δοκίμασε «Εμφάνιση όλων των αγώνων» ή «Ανανέωση δεδομένων»."
    )
else:
    rows = []
    for _, match in upcoming.iterrows():
        prior = matches[matches.date < match.date]
        hx, ax, _ = estimate_team_rates(prior, match.home, match.away)
        ph, pd_, pa, overs, btts, _ = calculate(hx, ax)
        rows.append({
            "Ημερομηνία": match.date.strftime("%d/%m/%Y"),
            "Ώρα": match.time or "—",
            "Αγωνιστική": match["round"],
            "Αγώνας": f'{match.home} – {match.away}',
            "1": pct(ph),
            "X": pct(pd_),
            "2": pct(pa),
            "Over 2.5": pct(overs[2.5]),
            "BTTS Ναι": pct(btts),
            "xG μοντέλου": f"{hx:.2f} – {ax:.2f}",
        })
    prediction_df = pd.DataFrame(rows)
    st.dataframe(prediction_df, use_container_width=True, hide_index=True)

    st.subheader("Αναλυτική ανάλυση αγώνα")
    labels = [
        f'{m.date.strftime("%d/%m/%Y")} · {m.home} – {m.away}'
        for _, m in upcoming.iterrows()
    ]
    chosen = st.selectbox("Επίλεξε αγώνα", labels)
    match = upcoming.iloc[labels.index(chosen)]
    prior = matches[matches.date < match.date]
    hx, ax, sample_games = estimate_team_rates(prior, match.home, match.away)
    ph, pdraw, pa, overs, btts, _ = calculate(hx, ax)

    st.caption(
        f'{match["round"]} · {match.date.strftime("%d/%m/%Y")} · '
        f'Ιστορικό δείγμα: {sample_games} αγώνες ανά ομάδα (μέγιστο κοινό πλήθος).'
    )
    a, b = st.columns(2)
    a.metric(match.home, f"{hx:.2f} αναμενόμενα γκολ")
    b.metric(match.away, f"{ax:.2f} αναμενόμενα γκολ")

    st.markdown("**Πιθανότητες 1X2**")
    p1, px, p2 = st.columns(3)
    p1.metric("1 · Γηπεδούχος", pct(ph), f"Fair odds {1/ph:.2f}" if ph else "—")
    px.metric("X · Ισοπαλία", pct(pdraw), f"Fair odds {1/pdraw:.2f}" if pdraw else "—")
    p2.metric("2 · Φιλοξενούμενος", pct(pa), f"Fair odds {1/pa:.2f}" if pa else "—")

    st.markdown("**Γκολ και BTTS**")
    goal_rows = []
    for line in (1.5, 2.5, 3.5):
        prob = overs[line]
        goal_rows.append({
            "Αγορά": f"Over {line}", "Πιθανότητα": pct(prob),
            "Fair odds": f"{1/prob:.2f}" if prob else "—"
        })
        under = 1 - prob
        goal_rows.append({
            "Αγορά": f"Under {line}", "Πιθανότητα": pct(under),
            "Fair odds": f"{1/under:.2f}" if under else "—"
        })
    goal_rows.extend([
        {"Αγορά": "BTTS Ναι", "Πιθανότητα": pct(btts), "Fair odds": f"{1/btts:.2f}" if btts else "—"},
        {"Αγορά": "BTTS Όχι", "Πιθανότητα": pct(1-btts), "Fair odds": f"{1/(1-btts):.2f}" if btts < 1 else "—"},
    ])
    st.dataframe(pd.DataFrame(goal_rows), use_container_width=True, hide_index=True)

    st.markdown("**Προαιρετική σύγκριση με αποδόσεις αγοράς**")
    st.caption("Το EV είναι ενδεικτικό και δεν αποτελεί σύσταση στοιχηματισμού.")
    odds_cols = st.columns(3)
    o1 = odds_cols[0].number_input("Απόδοση 1", min_value=1.01, value=2.00, step=0.05)
    ox = odds_cols[1].number_input("Απόδοση X", min_value=1.01, value=3.30, step=0.05)
    o2 = odds_cols[2].number_input("Απόδοση 2", min_value=1.01, value=3.50, step=0.05)
    evs = [(ph, o1), (pdraw, ox), (pa, o2)]
    ev_df = pd.DataFrame([
        {
            "Αγορά": name,
            "Πιθανότητα μοντέλου": pct(prob),
            "Απόδοση": odd,
            "EV": f"{(prob * odd - 1) * 100:.1f}%"
        }
        for name, (prob, odd) in zip(["1", "X", "2"], evs)
    ])
    st.dataframe(ev_df, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Προειδοποίηση: Οι προβλέψεις είναι πειραματικές και βασίζονται σε ιστορικά γκολ. "
    "Το backtesting δεν εγγυάται μελλοντική ακρίβεια. Δεν αποτελεί στοιχηματική "
    "ή οικονομική συμβουλή. Χρησιμοποίησε το σύστημα μόνο για αξιολόγηση σε paper mode."
)
