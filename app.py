import math
from datetime import datetime, date, timezone
from collections import defaultdict

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="FOOTBALL AI PRO V5", page_icon="⚽", layout="wide")

# ------------------------------------------------------------
# FOOTBALL AI PRO V5
# V4 model + persistent prediction history in Supabase.
# Experimental research tool only. No betting recommendations.
# ------------------------------------------------------------
START_YEAR = 2018
CURRENT_START_YEAR = date.today().year if date.today().month >= 7 else date.today().year - 1
CURRENT_SEASON = f"{CURRENT_START_YEAR}-{str(CURRENT_START_YEAR + 1)[-2:]}"
SEASONS = [f"{year}-{str(year + 1)[-2:]}" for year in range(START_YEAR, CURRENT_START_YEAR + 1)]
DATA_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
MODEL_VERSION = "V5 (V4 model)"

st.title("⚽ FOOTBALL AI PRO V5")
st.caption("Premier League • V3 vs V4 backtesting • Persistent prediction history")
st.warning(
    "Πειραματικό μοντέλο Poisson για εκπαιδευτική αξιολόγηση. "
    "Δεν αποτελεί εκπαιδευμένο επαγγελματικό σύστημα, δεν εγγυάται κέρδη "
    "και δεν παρέχει στοιχηματικές συστάσεις. Paper/research mode only."
)

# ---------------- Supabase connection ----------------
def supabase_config():
    try:
        url = st.secrets["SUPABASE_URL"].rstrip("/")
        key = st.secrets["SUPABASE_SECRET_KEY"]
        if not url or not key:
            return None, None
        return url, key
    except Exception:
        return None, None

def supabase_request(method, path="predictions", params=None, payload=None):
    url, key = supabase_config()
    if not url or not key:
        return None, "Δεν έχουν ρυθμιστεί τα Supabase Secrets στο Streamlit."
    headers = {
        "apikey": key,
        
        "Content-Type": "application/json",
    }
    try:
        response = requests.request(
            method,
            f"{url}/rest/v1/{path}",
            headers=headers,
            params=params,
            json=payload,
            timeout=25,
        )
        if response.status_code not in (200, 201, 204):
            return None, f"Supabase error {response.status_code}: {response.text[:500]}"
        if response.status_code == 204 or not response.text:
            return [], None
        return response.json(), None
    except Exception as exc:
        return None, f"Σφάλμα σύνδεσης Supabase: {exc}"

def save_prediction(fx, hxg, axg, probs):
    match_day = pd.Timestamp(fx["date"]).date().isoformat()
    home, away = str(fx["home"]), str(fx["away"])
    query = {
        "select": "id",
        "match_date": f"eq.{match_day}",
        "home_team": f"eq.{home}",
        "away_team": f"eq.{away}",
        "model_version": f"eq.{MODEL_VERSION}",
        "limit": "1",
    }
    existing, error = supabase_request("GET", params=query)
    if error:
        return False, error
    if existing:
        return False, None

    now = datetime.now(timezone.utc).isoformat()
    record = {
        "match_date": match_day,
        "home_team": home,
        "away_team": away,
        "model_version": MODEL_VERSION,
        "p_home": float(probs["p_home"]),
        "p_draw": float(probs["p_draw"]),
        "p_away": float(probs["p_away"]),
        "over_15": float(probs["over15"]),
        "over_25": float(probs["over25"]),
        "over_35": float(probs["over35"]),
        "btts_yes": float(probs["btts"]),
        "source_type": "live_fixture",
        "expected_home_goals": float(hxg),
        "expected_away_goals": float(axg),
        "prediction_created_at": now,
        "is_historical_reconstruction": False,
    }
    _, error = supabase_request("POST", payload=record)
    return error is None, error
def save_historical_reconstructions(records):
    """Save reconstructed V4 predictions without changing existing records."""
    existing, error = supabase_request(
        "GET",
        params={
            "select": "match_date,home_team,away_team",
            "source_type": "eq.historical_reconstruction",
            "limit": "10000",
        },
    )
    if error:
        return 0, error

    known = {
        (str(x["match_date"]), str(x["home_team"]), str(x["away_team"]))
        for x in (existing or [])
    }

    now = datetime.now(timezone.utc).isoformat()
    new_rows = []

    for r in records:
        match_day = pd.Timestamp(r["date"]).date().isoformat()
        home, away = str(r["home"]), str(r["away"])
        key = (match_day, home, away)

        if key in known:
            continue

        probs = outcome_probabilities(r["v4_hxg"], r["v4_axg"])

        new_rows.append({
            "match_date": match_day,
            "home_team": home,
            "away_team": away,
            "model_version": "V5 historical reconstruction (V4 model)",
            "p_home": float(probs["p_home"]),
            "p_draw": float(probs["p_draw"]),
            "p_away": float(probs["p_away"]),
            "over_15": float(probs["over15"]),
            "over_25": float(probs["over25"]),
            "over_35": float(probs["over35"]),
            "btts_yes": float(probs["btts"]),
            "actual_home_goals": int(r["hg"]),
            "actual_away_goals": int(r["ag"]),
            "source_type": "historical_reconstruction",
            "expected_home_goals": float(r["v4_hxg"]),
            "expected_away_goals": float(r["v4_axg"]),
            "prediction_created_at": now,
            "settled_at": now,
            "is_historical_reconstruction": True,
        })
        known.add(key)

    saved = 0
    for start in range(0, len(new_rows), 100):
        batch = new_rows[start:start + 100]
        _, error = supabase_request("POST", payload=batch)
        if error:
            return saved, error
        saved += len(batch)

    return saved, None

def load_prediction_history(limit=1000):
    params = {
        "select": "*",
        "order": "match_date.desc,prediction_created_at.desc",
        "limit": str(limit),
    }
    return supabase_request("GET", params=params)

def settle_completed_predictions(matches):
    """Attach final scores to previously saved live predictions."""
    pending, error = supabase_request(
        "GET",
        params={
            "select": "id,match_date,home_team,away_team",
            "actual_home_goals": "is.null",
            "actual_away_goals": "is.null",
            "limit": "1000",
        },
    )
    if error or not pending:
        return 0, error

    lookup = {}
    for _, row in matches.iterrows():
        key = (pd.Timestamp(row.date).date().isoformat(), str(row.home), str(row.away))
        lookup[key] = (int(row.hg), int(row.ag))

    settled = 0
    for item in pending:
        key = (str(item["match_date"]), str(item["home_team"]), str(item["away_team"]))
        score = lookup.get(key)
        if score is None:
            continue
        _, patch_error = supabase_request(
            "PATCH",
            params={"id": f"eq.{item['id']}"},
            payload={
                "actual_home_goals": score[0],
                "actual_away_goals": score[1],
                "settled_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        if patch_error:
            return settled, patch_error
        settled += 1
    return settled, None

# ---------------- Football data ----------------
@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_season(season):
    response = requests.get(DATA_URL.format(season=season), timeout=25)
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
    all_rows, errors = [], []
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
    league_scored = float(prior.hg.mean()) if venue != "away" else float(prior.ag.mean())
    league_conceded = float(prior.ag.mean()) if venue != "away" else float(prior.hg.mean())
    n = len(subset)
    weight = n / (n + 6.0)
    mean_scored = weight * float(scored.mean()) + (1 - weight) * league_scored
    mean_conceded = weight * float(conceded.mean()) + (1 - weight) * league_conceded
    recent = all_team.sort_values("date").tail(recent_n)
    recent_scored, recent_conceded = [], []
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
        "scored": mean_scored, "conceded": mean_conceded,
        "recent_scored": recent_scored_mean, "recent_conceded": recent_conceded_mean,
        "n": n,
    }

def predict_v3(prior, home, away):
    if prior.empty:
        return 1.45, 1.15
    home_rates = team_rates(prior, home, venue=None)
    away_rates = team_rates(prior, away, venue=None)
    league_home = max(0.2, float(prior.hg.mean()))
    league_away = max(0.2, float(prior.ag.mean()))
    if not home_rates or not away_rates:
        return league_home, league_away
    avg = (league_home + league_away) / 2
    hxg = league_home * safe_div(home_rates["scored"], avg) * safe_div(away_rates["conceded"], avg)
    axg = league_away * safe_div(away_rates["scored"], avg) * safe_div(home_rates["conceded"], avg)
    return min(4.0, max(0.2, hxg)), min(4.0, max(0.2, axg))

def predict_v4(prior, home, away, recent_n=8):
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
    home_attack_venue = safe_div(h_home["scored"], league_home)
    home_defence_venue = safe_div(h_home["conceded"], league_away)
    away_attack_venue = safe_div(a_away["scored"], league_away)
    away_defence_venue = safe_div(a_away["conceded"], league_home)
    home_recent_attack = safe_div(h_all["recent_scored"], league_avg)
    home_recent_defence = safe_div(h_all["recent_conceded"], league_avg)
    away_recent_attack = safe_div(a_all["recent_scored"], league_avg)
    away_recent_defence = safe_div(a_all["recent_conceded"], league_avg)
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
    for a, p in zip(actual, probs):
        onehot = [1.0 if i == a else 0.0 for i in range(3)]
        briers.append(sum((p[i] - onehot[i]) ** 2 for i in range(3)) / 3.0)
        losses.append(-math.log(max(1e-15, p[a])))
    return {"matches": len(records), "hit": hit, "brier": sum(briers)/len(briers), "logloss": sum(losses)/len(losses)}

@st.cache_data(show_spinner=False)
def run_backtest(matches, min_history=40):
    records = []
    data = matches.sort_values(["date", "home", "away"]).reset_index(drop=True)
    for _, match in data.iterrows():
        prior = data[data.date < match.date]
        if len(prior) < min_history:
            continue
        v3_hxg, v3_axg = predict_v3(prior, match.home, match.away)
        v4_hxg, v4_axg = predict_v4(prior, match.home, match.away)
        p3, p4 = outcome_probabilities(v3_hxg, v3_axg), outcome_probabilities(v4_hxg, v4_axg)
        actual = 0 if match.hg > match.ag else (1 if match.hg == match.ag else 2)
        records.append({
            "date": match.date, "home": match.home, "away": match.away,
            "score": f"{match.hg}-{match.ag}", "hg": int(match.hg), "ag": int(match.ag),
            "actual": actual,
            "v3_probs": [p3["p_home"], p3["p_draw"], p3["p_away"]],
            "v4_probs": [p4["p_home"], p4["p_draw"], p4["p_away"]],
            "v3_pick": ["1", "X", "2"][max(range(3), key=lambda i: [p3["p_home"], p3["p_draw"], p3["p_away"]][i])],
            "v4_pick": ["1", "X", "2"][max(range(3), key=lambda i: [p4["p_home"], p4["p_draw"], p4["p_away"]][i])],
            "v3_hxg": v3_hxg, "v3_axg": v3_axg, "v4_hxg": v4_hxg, "v4_axg": v4_axg,
        })
    return records

def fair_odds(prob):
    return "—" if prob <= 0 else f"{1 / prob:.2f}"

# ---------------- Main data load ----------------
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

# Try to settle saved predictions whenever fresh results are loaded.
settled_count, settle_error = settle_completed_predictions(matches)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 V3 vs V4 Backtesting", "🔮 Επόμενοι αγώνες", "🗂️ Ιστορικό προβλέψεων", "ℹ️ Μεθοδολογία"
])

with tab1:
    st.subheader("Σύγκριση V3 και V4 στους ίδιους ιστορικούς αγώνες")
    st.write("Κάθε αγώνας προβλέπεται με δεδομένα που είχαν ημερομηνία αυστηρά πριν από τον αγώνα. Αγώνες της ίδιας ημερομηνίας δεν χρησιμοποιούνται.")
    min_history = st.slider("Ελάχιστοι προηγούμενοι αγώνες πριν αρχίσει το backtest", 20, 150, 40, 10)
    with st.spinner("Εκτέλεση χρονολογικού backtest..."):
        records = run_backtest(matches, min_history)
    if not records:
        st.info("Δεν υπάρχουν αρκετοί ιστορικοί αγώνες για το επιλεγμένο όριο.")
    else:
        m3, m4 = calculate_metrics(records, "v3"), calculate_metrics(records, "v4")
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
            for idx, label in enumerate(["Νίκη γηπεδούχου (1)", "Ισοπαλία (X)", "Νίκη φιλοξενούμενου (2)"]):
                subset = [r for r in records if r["actual"] == idx]
                if subset:
                    correct3 = sum(r["v3_pick"] == ["1", "X", "2"][idx] for r in subset) / len(subset)
                    correct4 = sum(r["v4_pick"] == ["1", "X", "2"][idx] for r in subset) / len(subset)
                    st.write(f"**{label}:** {len(subset)} αγώνες • V3 {correct3:.1%} • V4 {correct4:.1%}")
        recent_rows = [{
            "Ημερομηνία": r["date"].date().isoformat(),
            "Αγώνας": f"{r['home']} – {r['away']}", "Σκορ": r["score"],
            "V3": r["v3_pick"], "V4": r["v4_pick"], "Πραγματικό": ["1", "X", "2"][r["actual"]],
        } for r in records[-40:][::-1]]
        st.subheader("Πρόσφατοι αγώνες backtesting")
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
        st.info("Η σύγκριση V3 είναι ανακατασκευασμένο baseline και όχι εγγυημένα byte-for-byte αναπαραγωγή της παλιάς έκδοσης. Το V4 παραμένει πειραματικό.")

with tab2:
    st.subheader("Προβλέψεις επόμενων αγώνων")
    today = pd.Timestamp(date.today())
    fixture_rows = []
    for season in SEASONS[-2:]:
        try:
            payload = requests.get(DATA_URL.format(season=season), timeout=25).json()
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
        predictions, saved_count, save_errors = [], 0, []
        for _, fx in fixtures.iterrows():
            prior = matches[matches.date < fx.date]
            if prior.empty:
                prior = matches
            hxg, axg = predict_v4(prior, str(fx.home), str(fx.away))
            probs = outcome_probabilities(hxg, axg)
            saved, error = save_prediction(fx, hxg, axg, probs)
            if saved:
                saved_count += 1
            if error and not save_errors:
                save_errors.append(error)
            predictions.append({
                "Ημερομηνία": fx.date.date().isoformat(), "Γηπεδούχος": fx.home, "Φιλοξενούμενος": fx.away,
                "xG γηπεδούχου": round(hxg, 2), "xG φιλοξενούμενου": round(axg, 2),
                "1": f"{probs['p_home']:.1%}", "X": f"{probs['p_draw']:.1%}", "2": f"{probs['p_away']:.1%}",
                "Fair odds 1": fair_odds(probs["p_home"]), "Fair odds X": fair_odds(probs["p_draw"]), "Fair odds 2": fair_odds(probs["p_away"]),
                "Over 1.5": f"{probs['over15']:.1%}", "Over 2.5": f"{probs['over25']:.1%}",
                "Over 3.5": f"{probs['over35']:.1%}", "BTTS": f"{probs['btts']:.1%}",
            })
        st.dataframe(pd.DataFrame(predictions), use_container_width=True, hide_index=True)
        if save_errors:
            st.error("Δεν αποθηκεύτηκαν οι προβλέψεις στο Supabase. " + save_errors[0])
        else:
            st.success(f"Οι νέες προβλέψεις αποθηκεύτηκαν στο ιστορικό: {saved_count}. Οι ήδη αποθηκευμένοι αγώνες δεν αντιγράφονται ξανά.")

with tab3:
    st.subheader("Μόνιμο ιστορικό προβλέψεων")
    st.caption("Οι προβλέψεις αποθηκεύονται στο Supabase όταν εμφανίζονται στους επόμενους αγώνες. Τα τελικά σκορ συμπληρώνονται αυτόματα όταν εντοπιστούν στα δεδομένα.")
    if settled_count:
        st.success(f"Ενημερώθηκαν με τελικό σκορ {settled_count} αποθηκευμένες προβλέψεις.")
    if settle_error:
        st.warning(settle_error)
    st.divider()
    st.subheader("Ανακατασκευή προηγούμενων αγώνων")
    st.caption("Δημιουργεί ιστορικές προβλέψεις V4 με βάση αποκλειστικά δεδομένα πριν από κάθε αγώνα.")

    if st.button("Ανακατασκευή ιστορικών προβλέψεων", type="primary"):
        with st.spinner("Υπολογισμός και αποθήκευση ιστορικών προβλέψεων..."):
            historical_records = run_backtest(matches, 40)
            saved_count, historical_error = save_historical_reconstructions(historical_records)

        if historical_error:
            st.error("Παρουσιάστηκε πρόβλημα: " + historical_error)
        else:
            st.success(f"Αποθηκεύτηκαν {saved_count} νέες ιστορικές προβλέψεις.")
            st.rerun()

    history, history_error = load_prediction_history()
    if history_error:
        st.error("Δεν ήταν δυνατή η ανάγνωση του ιστορικού. " + history_error)
    elif not history:
        st.info("Δεν υπάρχουν ακόμη αποθηκευμένες προβλέψεις. Άνοιξε την καρτέλα «Επόμενοι αγώνες» για να αποθηκευτούν.")
    else:
        hist = pd.DataFrame(history)
        st.metric("Αποθηκευμένες προβλέψεις", len(hist))
        if "actual_home_goals" in hist.columns and "actual_away_goals" in hist.columns:
            completed = hist.dropna(subset=["actual_home_goals", "actual_away_goals"]).copy()
        else:
            completed = pd.DataFrame()
        if not completed.empty:
            completed["actual_pick"] = completed.apply(
                lambda r: "1" if r.actual_home_goals > r.actual_away_goals else ("X" if r.actual_home_goals == r.actual_away_goals else "2"), axis=1
            )
            completed["predicted_pick"] = completed.apply(
                lambda r: ["1", "X", "2"][max(range(3), key=lambda i: [float(r.p_home or 0), float(r.p_draw or 0), float(r.p_away or 0)][i])], axis=1
            )
            st.metric("Αγώνες με τελικό αποτέλεσμα", len(completed))
            st.metric("Ιστορικό 1X2 hit rate", f"{(completed.actual_pick == completed.predicted_pick).mean():.1%}")
        view = pd.DataFrame()
        view["Ημερομηνία"] = hist["match_date"]
        view["Αγώνας"] = hist["home_team"].astype(str) + " – " + hist["away_team"].astype(str)
        view["Μοντέλο"] = hist["model_version"]
        view["P(1)"] = hist["p_home"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        view["P(X)"] = hist["p_draw"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        view["P(2)"] = hist["p_away"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        view["Over 2.5"] = hist["over_25"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        view["BTTS"] = hist["btts_yes"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
        view["Τελικό σκορ"] = hist.apply(
            lambda r: f"{int(r.actual_home_goals)}-{int(r.actual_away_goals)}"
            if pd.notna(r.get("actual_home_goals")) and pd.notna(r.get("actual_away_goals")) else "Εκκρεμεί", axis=1
        )
        view["Τύπος"] = hist.get("source_type", pd.Series([""] * len(hist))).fillna("")
        st.dataframe(view, use_container_width=True, hide_index=True)
        csv = hist.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Εξαγωγή ιστορικού σε CSV", data=csv, file_name="football_ai_prediction_history.csv", mime="text/csv")

with tab4:
    st.subheader("Πώς λειτουργεί η έκδοση V5")
    st.markdown("""
    **Μοντέλο προβλέψεων (V4)**
    - Poisson με ξεχωριστά στατιστικά εντός/εκτός έδρας.
    - Συνδυάζει απόδοση έδρας/εκτός (70%) με πρόσφατη φόρμα 8 αγώνων (30%).
    - Παράγει πιθανότητες 1X2, Over/Under και BTTS.

    **Ιστορικό V5**
    - Αποθηκεύει στιγμιότυπο πρόβλεψης στο Supabase όταν εμφανίζεται νέος επόμενος αγώνας.
    - Δεν δημιουργεί δεύτερη εγγραφή για τον ίδιο αγώνα και την ίδια έκδοση μοντέλου.
    - Συμπληρώνει το πραγματικό σκορ όταν αυτό εμφανιστεί στα δεδομένα OpenFootball.
    - Οι αποθηκευμένες εγγραφές παραμένουν διαθέσιμες μετά από επανεκκίνηση της εφαρμογής.

    **Σημαντικός περιορισμός**
    - Οι προβλέψεις που είχαν εμφανιστεί πριν από την ενεργοποίηση της αποθήκευσης δεν μπορούν να ανακτηθούν ως αρχικά στιγμιότυπα. Το backtesting είναι ανακατασκευή και όχι καταγραφή πρόβλεψης που είχε αποθηκευτεί τότε.
    - Δεν περιλαμβάνει τραυματισμούς, ενδεκάδες, προπονητές, μεταγραφές ή πραγματικά xG δεδομένα.
    - Το backtest είναι ιστορική αξιολόγηση, όχι απόδειξη μελλοντικής απόδοσης.
    """)

st.divider()
st.caption("FOOTBALL AI PRO V5 • OpenFootball data • Supabase prediction history • Experimental research only")
