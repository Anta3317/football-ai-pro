# FOOTBALL AI PRO — Starter v2

## Τι περιλαμβάνει
- Αυτόματη λήψη προγράμματος και αποτελεσμάτων Premier League από OpenFootball.
- Λίστα επερχόμενων αγώνων με εκτιμήσεις 1X2, Over 2.5 και BTTS.
- Αναλυτική σελίδα ανά αγώνα: Poisson probabilities, fair odds και προαιρετικό EV με χειροκίνητες αποδόσεις.
- Paper mode — δεν τοποθετεί στοιχήματα.

## Εγκατάσταση
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Πηγή δεδομένων
OpenFootball football.json:
https://github.com/openfootball/football.json

Η εφαρμογή διαβάζει αυτόματα το αρχείο της τρέχουσας σεζόν. Τα δεδομένα μπορεί να έχουν καθυστέρηση ή ελλείψεις. Δεν παρέχονται live odds, xG, lineups ή injuries.

## Σημαντικό
Το μοντέλο είναι αρχική Poisson baseline εκτίμηση από γκολ υπέρ/κατά, όχι εκπαιδευμένο Machine Learning. Οι πιθανότητες δεν εγγυώνται κέρδος. Απαιτείται walk-forward backtesting και calibration πριν από οποιαδήποτε χρήση πέρα από πειραματισμό.
