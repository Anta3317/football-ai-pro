import math
from datetime import datetime, date
from collections import defaultdict

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="FOOTBALL AI PRO V4", page_icon="⚽", layout="wide")

# ------------------------------------------------------------
# FOOTBALL AI PRO V4
# V3 baseline vs V4 venue + recent-form Poisson model.
# Experimental research tool only. No betting recommendations.
# ------------------------------------------------------------

START_YEAR = 2018
CURRENT_START_YEAR = date.today().year if date.today().month >= 7 else date.today().year - 1
CURRENT_SEASON = f"{CURRENT_START_YEAR}-{str(CURRENT_START_YEAR + 1)[-2:]}"
SEASONS = [f"{year}-{str(year + 1)[-2:]}" for year in range(START_YEAR, CURRENT_START_YEAR + 1)]
DATA_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"

st.title("⚽ FOOTBALL AI PRO V4")
st.caption("Premier League • Chronological backtesting • V3 vs V4")

st.warning(
    "Πειραματικό μοντέλο Poisson για εκπαιδευτική αξιολόγηση. "
    "Δεν αποτελεί εκπαιδευμένο επαγγελματικό σύστημα, δεν εγγυάται κέρδη "
    "και δεν παρέχει στοιχηματικές συστάσεις. Paper/research mode only."
)


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_season(season):
    url = DATA_URL.format(season=season)
    response = requests.get(url, timeout=25)
    response.raise_for_status()
    payload = response.json()
    rows = []
    for item in payload.get("matches", []):
        try:
            match_date = pd.to_datetime(item.get("date"), errors="coerce")
            if pd.isna(match_date):
                continue
            score = item.get("score") or {}
            full_time = score.get("ft") if isinstance(score, dict) else None
            if not full_time or len(full_time) < 2:
                continue
            home_goals, away_goals = full_time[0], full_time[1]
            if home_goals is None or away_goals is None:
                continue
            rows.append({
                "date": match_date.normalize(),
                "home": str(item.get("team1", "")).strip(),
                "away": str(item.get("team2", "")).strip(),
                "hg": int(home_goals),
                "ag": int(away_goals),
                "season": season,
            })
        except (TypeError, ValueError, KeyError):
            continue
    return rows


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_all_matches(seasons):
    all_rows = []
    errors = []
    for season in seasons:
        try:
            all_rows.extend(load_season(season))
        except Exception as exc:
            errors.append(f"{season}: {exc}")
    if not all_rows:
        return pd.DataFrame(), errors
    frame = pd.DataFrame(all_rows)
    frame = frame.drop_duplicates(subset=["date", "home", "away"], keep="last")
    frame = frame.sort_values(["date", "home", "away"]).reset_index(drop=True)
    return frame, errors


def poisson_pmf(k, lam):
    lam = max(0.05, float(lam))
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def outcome_probabilities(home_xg, away_xg, max_goals=10):
    home_win = draw = away_win = 0.0
    over15 = over25 = over35 = btts = 0.0
    for h in range(max_goals + 1):
        ph = poisson_pmf(h, home_xg)
        for a in range(max_goals + 1):
            p = ph * poisson_pmf(a, away_xg)
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
            if h + a >= 2:
                over15 += p
            if h + a >= 3:
                over25 += p
            if h + a >= 4:
                over35 += p
            if h > 0 and a > 0:
                btts += p
    total = home_win + draw + away_win
    if total:
        home_win, draw, away_win = home_win / total, draw / total, away_win / total
    return {
        "p_home": home_win, "p_draw": draw, "p_away": away_win,
        "over15": over15, "over25": over25, "over35": over35, "btts": btts,
    }


def safe_div(a, b, default=1.0):
    return a / b if b else default


def team_rates(prior, team, venue=None, recent_n=8):
    """Smoothed scoring/conceding rates for one team."""
    if prior.empty:
        return None

    all_team = prior[(prior.home == team) | (prior.away == team)]
    if venue == "home":
        subset = prior[prior.home == team]
        scored_col, conceded_col = "hg", "ag"
    elif venue == "away":
        subset = prior[prior.away == team]
        scored_col, conceded_col = "ag", "hg"
    else:
        subset = all_team.copy()
        subset["_scored"] = subset.apply(lambda r: r.hg if r.home == team else r.ag, axis=1)
        subset["_conceded"] = subset.apply(lambda r: r.ag if r.home == team else r.hg, axis=1)
        scored_col, conceded_col = "_scored", "_conceded"

    if subset.empty:
        return None

    scored = subset[scored_col].astype(float)
    conceded = subset[conceded_col].astype(float)
    # Shrink team rates toward broad league averages to reduce small-sample noise.
    league_scored = float(prior.hg.mean()) if venue != "away" else float(prior.ag.mean())
    league_conceded = float(prior.ag.mean()) if venue != "away" else float(prior.hg.mean())
    n = len(subset)
    weight = n / (n + 6.0)
    mean_scored = weight * float(scored.mean()) + (1 - weight) * league_scored
    mean_conceded = weight * float(conceded.mean()) + (1 - weight) * league_conceded

    recent = all_team.sort_values("date").tail(recent_n)
    recent_scored = []
    recent_conceded = []
    for _, row in recent.iterrows():
        if row.home == team:
            recent_scored.append(float(row.hg))
            recent_conceded.append(float(row.ag))
        else:
            recent_scored.append(float(row.ag))
            recent_conceded.append(float(row.hg))
    if recent_scored:
        recent_scored_mean = sum(recent_scored) / len(recent_scored)
        recent_conceded_mean = sum(recent_conceded) / len(recent_conceded)
    else:
        recent_scored_mean, recent_conceded_mean = mean_scored, mean_conceded

    return {
        "scored": mean_scored,
        "conceded": mean_conceded,
        "recent_scored": recent_scored_mean,
        "recent_conceded": recent_conceded_mean,
        "n": n,
    }


def predict_v3(prior, home, away):
    """V3-style baseline: overall team attack/defence, no venue or recent-form adjustment."""
    if prior.empty:
        return 1.45, 1.15
    home_rates = team_rates(prior, home, venue=None)
    away_rates = team_rates(prior, away, venue=None)
    league_home = max(0.2, float(prior.hg.mean()))
    league_away = max(0.2, float(prior.ag.mean()))
    if not home_rates or not away_rates:
        return league_home, league_away
    home_attack = safe_div(home_rates["scored"], (league_home + league_away) / 2)
    home_defence = safe_div(home_rates["conceded"], (league_home + league_away) / 2)
    away_attack = safe_div(away_rates["scored"], (league_home + league_away) / 2)
    away_defence = safe_div(away_rates["conceded"], (league_home + league_away) / 2)
    hxg = league_home * home_attack * away_defence
    axg = league_away * away_attack * home_defence
    return min(4.0, max(0.2, hxg)), min(4.0, max(0.2, axg))


def predict_v4(prior, home, away, recent_n=8):
    """V4: venue-specific performance plus recent form, with shrinkage."""
    if prior.empty:
        return 1.45, 1.15

    league_home = max(0.2, float(prior.hg.mean()))
    league_away = max(0.2, float(prior.ag.mean()))
    league_avg = (league_home + league_away) / 2

    h_home = team_rates(prior, home, venue="home", recent_n=recent_n)
    h_all = team_rates(prior, home, venue=None, recent_n=recent_n)
    a_away = team_rates(prior, away, venue="away", recent_n=recent_n)
    a_all = team_rates(prior, away, venue=None, recent_n=recent_n)

    if not h_home or not a_away or not h_all or not a_all:
        return predict_v3(prior, home, away)

    # Venue-specific attack/defence indices.
    home_attack_venue = safe_div(h_home["scored"], league_home)
    home_defence_venue = safe_div(h_home["conceded"], league_away)
    away_attack_venue = safe_div(a_away["scored"], league_away)
    away_defence_venue = safe_div(a_away["conceded"], league_home)

    # Recent form indices, normalized against the league's overall scoring level.
    home_recent_attack = safe_div(h_all["recent_scored"], league_avg)
    home_recent_defence = safe_div(h_all["recent_conceded"], league_avg)
    away_recent_attack = safe_div(a_all["recent_scored"], league_avg)
    away_recent_defence = safe_div(a_all["recent_conceded"], league_avg)

    # Blend venue performance (70%) and recent overall form (30%).
    h_att = 0.70 * home_attack_venue + 0.30 * home_recent_attack
    h_def = 0.70 * home_defence_venue + 0.30 * home_recent_defence
    a_att = 0.70 * away_attack_venue + 0.30 * away_recent_attack
    a_def = 0.70 * away_defence_venue + 0.30 * away_recent_defence

    hxg = league_home * h_att * a_def
    axg = league_away * a_att * h_def
    return min(4.0, max(0.2, hxg)), min(4.0, max(0.2, axg))


def calculate_metrics(records, prefix):
    if not records:
        return None
    actual = [r["actual"] for r in records]
    probs = [r[f"{prefix}_probs"] for r in records]
    pred = [max(range(3), key=lambda i: probs[j][i]) for j, _ in enumerate(records)]
    hit = sum(p == a for p, a in zip(pred, actual)) / len(actual)
    briers, losses = [], []
    eps = 1e-15
    for a, p in zip(actual, probs):
        onehot = [1.0 if i == a else 0.0 for i in range(3)]
        briers.append(sum((p[i] - onehot[i]) ** 2 for i in range(3)) / 3.0)
        losses.append(-math.log(max(eps, p[a])))
    return {
        "matches": len(records),
        "hit": hit,
        "brier": sum(briers) / len(briers),
        "logloss": sum(losses) / len(losses),
    }


@st.cache_data(show_spinner=False)
def run_backtest(matches, min_history=40):
    """Each match is predicted only with matches dated strictly earlier."""
    records = []
    data = matches.sort_values(["date", "home", "away"]).reset_index(drop=True)
    for idx, match in data.iterrows():
        prior = data[data.date < match.date]
        if len(prior) < min_history:
            continue
        v3_hxg, v3_axg = predict_v3(prior, match.home, match.away)
        v4_hxg, v4_axg = predict_v4(prior, match.home, match.away)
        p3 = outcome_probabilities(v3_hxg, v3_axg)
        p4 = outcome_probabilities(v4_hxg, v4_axg)
        actual = 0 if match.hg > match.ag else (1 if match.hg == match.ag else 2)
        records.append({
            "date": match.date,
            "home": match.home,
            "away": match.away,
            "score": f"{match.hg}-{match.ag}",
            "actual": actual,
            "v3_probs": [p3["p_home"], p3["p_draw"], p3["p_away"]],
            "v4_probs": [p4["p_home"], p4["p_draw"], p4["p_away"]],
            "v3_pick": ["1", "X", "2"][max(range(3), key=lambda i: [p3["p_home"], p3["p_draw"], p3["p_away"]][i])],
            "v4_pick": ["1", "X", "2"][max(range(3), key=lambda i: [p4["p_home"], p4["p_draw"], p4["p_away"]][i])],
            "v3_hxg": v3_hxg, "v3_axg": v3_axg,
            "v4_hxg": v4_hxg, "v4_axg": v4_axg,
        })
    return records


def fair_odds(prob):
    return "—" if prob <= 0 else f"{1 / prob:.2f}"


# Load data
with st.spinner("Φόρτωση ιστορικών αγώνων Premier League..."):
    matches, load_errors = load_all_matches(SEASONS)

if load_errors:
    with st.expander("Πληροφορίες φόρτωσης δεδομένων"):
        for err in load_errors:
            st.caption(err)

if matches.empty:
    st.error("Δεν ήταν δυνατή η φόρτωση ιστορικών δεδομένων από το OpenFootball. Δοκίμασε ανανέωση αργότερα.")
    st.stop()

st.caption(
    f"Δεδομένα: {matches.date.min().date()} έως {matches.date.max().date()} "
    f"• Σεζόν που ζητήθηκαν: {len(SEASONS)} • Αγώνες με τελικό σκορ: {len(matches)}"
)

tab1, tab2, tab3 = st.tabs(["📊 V3 vs V4 Backtesting", "🔮 Επόμενοι αγώνες", "ℹ️ Μεθοδολογία"])

with tab1:
    st.subheader("Σύγκριση V3 και V4 στους ίδιους ιστορικούς αγώνες")
    st.write(
        "Κάθε αγώνας προβλέπεται με δεδομένα που είχαν ημερομηνία αυστηρά πριν από τον αγώνα. "
        "Αγώνες της ίδιας ημερομηνίας δεν χρησιμοποιούνται."
    )
    min_history = st.slider("Ελάχιστοι προηγούμενοι αγώνες πριν αρχίσει το backtest", 20, 150, 40, 10)
    with st.spinner("Εκτέλεση χρονολογικού backtest..."):
        records = run_backtest(matches, min_history)

    if not records:
        st.info("Δεν υπάρχουν αρκετοί ιστορικοί αγώνες για το επιλεγμένο όριο.")
    else:
        m3 = calculate_metrics(records, "v3")
        m4 = calculate_metrics(records, "v4")
        c1, c2, c3 = st.columns(3)
        c1.metric("Αγώνες που ελέγχθηκαν", f"{len(records):,}")
        c2.metric("V4 − V3 Hit Rate", f"{(m4['hit'] - m3['hit']) * 100:+.2f} μονάδες")
        c3.metric("V4 − V3 Brier", f"{m4['brier'] - m3['brier']:+.4f}", help="Αρνητική διαφορά σημαίνει καλύτερο Brier για το V4.")

        comparison = pd.DataFrame([
            {"Μοντέλο": "V3 baseline", "1X2 Hit Rate": m3["hit"], "Brier Score": m3["brier"], "Log Loss": m3["logloss"]},
            {"Μοντέλο": "V4 venue + form", "1X2 Hit Rate": m4["hit"], "Brier Score": m4["brier"], "Log Loss": m4["logloss"]},
        ])
        display = comparison.copy()
        display["1X2 Hit Rate"] = display["1X2 Hit Rate"].map(lambda x: f"{x:.1%}")
        display["Brier Score"] = display["Brier Score"].map(lambda x: f"{x:.4f}")
        display["Log Loss"] = display["Log Loss"].map(lambda x: f"{x:.4f}")
        st.dataframe(display, use_container_width=True, hide_index=True)

        st.caption("Για Hit Rate: υψηλότερο είναι καλύτερο. Για Brier και Log Loss: χαμηλότερο είναι καλύτερο.")
        with st.expander("Αποτελέσματα ανά πραγματικό σημείο"):
            outcome_names = ["Νίκη γηπεδούχου (1)", "Ισοπαλία (X)", "Νίκη φιλοξενούμενου (2)"]
            for idx, label in enumerate(outcome_names):
                subset = [r for r in records if r["actual"] == idx]
                if subset:
                    correct3 = sum(r["v3_pick"] == ["1", "X", "2"][idx] for r in subset) / len(subset)
                    correct4 = sum(r["v4_pick"] == ["1", "X", "2"][idx] for r in subset) / len(subset)
                    st.write(f"**{label}:** {len(subset)} αγώνες • V3 {correct3:.1%} • V4 {correct4:.1%}")

        recent_rows = []
        for r in records[-40:][::-1]:
            recent_rows.append({
                "Ημερομηνία": r["date"].date().isoformat(),
                "Αγώνας": f"{r['home']} – {r['away']}",
                "Σκορ": r["score"],
                "V3": r["v3_pick"],
                "V4": r["v4_pick"],
                "Πραγματικό": ["1", "X", "2"][r["actual"]],
            })
        st.subheader("Πρόσφατοι αγώνες backtesting")
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)

        st.info(
            "Η σύγκριση V3 εδώ είναι ανακατασκευασμένο baseline με την απλή λογική Poisson της προηγούμενης έκδοσης, "
            "όχι εγγυημένα byte-for-byte αναπαραγωγή κάθε παλιού υπολογισμού. "
            "Το V4 είναι πειραματική παραλλαγή και πρέπει να αξιολογηθεί σε ανεξάρτητη περίοδο πριν θεωρηθεί βελτίωση."
        )

with tab2:
    st.subheader("Προβλέψεις επόμενων αγώνων")
    today = pd.Timestamp(date.today())
    # Fixtures in current season file can be present without a full-time score.
    fixture_rows = []
    for season in SEASONS[-2:]:
        try:
            url = DATA_URL.format(season=season)
            payload = requests.get(url, timeout=25).json()
            for item in payload.get("matches", []):
                d = pd.to_datetime(item.get("date"), errors="coerce")
                score = item.get("score") or {}
                ft = score.get("ft") if isinstance(score, dict) else None
                if pd.isna(d) or d.normalize() < today or (ft and len(ft) >= 2 and ft[0] is not None and ft[1] is not None):
                    continue
                fixture_rows.append({"date": d.normalize(), "home": item.get("team1"), "away": item.get("team2")})
        except Exception:
            pass

    fixtures = pd.DataFrame(fixture_rows).drop_duplicates() if fixture_rows else pd.DataFrame()
    if fixtures.empty:
        st.info("Δεν βρέθηκαν διαθέσιμοι μελλοντικοί αγώνες στη ροή δεδομένων αυτή τη στιγμή.")
    else:
        fixtures = fixtures.sort_values("date").head(30)
        predictions = []
        for _, fx in fixtures.iterrows():
            prior = matches[matches.date < fx.date]
            if prior.empty:
                prior = matches
            hxg, axg = predict_v4(prior, str(fx.home), str(fx.away))
            probs = outcome_probabilities(hxg, axg)
            predictions.append({
                "Ημερομηνία": fx.date.date().isoformat(),
                "Γηπεδούχος": fx.home,
                "Φιλοξενούμενος": fx.away,
                "xG γηπεδούχου": round(hxg, 2),
                "xG φιλοξενούμενου": round(axg, 2),
                "1": f"{probs['p_home']:.1%}",
                "X": f"{probs['p_draw']:.1%}",
                "2": f"{probs['p_away']:.1%}",
                "Fair odds 1": fair_odds(probs["p_home"]),
                "Fair odds X": fair_odds(probs["p_draw"]),
                "Fair odds 2": fair_odds(probs["p_away"]),
                "Over 1.5": f"{probs['over15']:.1%}",
                "Over 2.5": f"{probs['over25']:.1%}",
                "Over 3.5": f"{probs['over35']:.1%}",
                "BTTS": f"{probs['btts']:.1%}",
            })
        st.dataframe(pd.DataFrame(predictions), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Πώς λειτουργεί η έκδοση V4")
    st.markdown(
        """
        **V3 baseline**
        - Poisson με γενικούς δείκτες επίθεσης και άμυνας κάθε ομάδας.
        - Δεν εφαρμόζει ξεχωριστή προσαρμογή έδρας/εκτός έδρας ή πρόσφατης φόρμας.

        **V4 experimental**
        - Χρησιμοποιεί ξεχωριστά στατιστικά όταν η ομάδα παίζει εντός ή εκτός.
        - Συνδυάζει την απόδοση έδρας/εκτός (70%) με την πρόσφατη φόρμα των τελευταίων 8 αγώνων (30%).
        - Κάνει εξομάλυνση (shrinkage), ώστε λίγοι αγώνες να μην επηρεάζουν υπερβολικά τις εκτιμήσεις.
        - Μετατρέπει τα αναμενόμενα γκολ σε πιθανότητες 1X2, Over/Under και BTTS μέσω Poisson.

        **Έλεγχος χρονικής διαρροής**
        - Για κάθε ιστορικό αγώνα χρησιμοποιούνται μόνο αποτελέσματα με ημερομηνία αυστηρά μικρότερη από την ημερομηνία του αγώνα.
        - Όλοι οι αγώνες της ίδιας ημερομηνίας αποκλείονται από τα δεδομένα πρόβλεψης εκείνης της ημέρας.

        **Περιορισμοί**
        - Δεν περιλαμβάνει τραυματισμούς, ενδεκάδες, προπονητές, μεταγραφές ή πραγματικά xG δεδομένα.
        - Τα ονόματα και η δυναμικότητα των ομάδων αλλάζουν με τα χρόνια.
        - Το backtest είναι ιστορική αξιολόγηση, όχι απόδειξη μελλοντικής απόδοσης.
        """
    )

st.divider()
st.caption("FOOTBALL AI PRO V4 • OpenFootball data • Experimental research only")
