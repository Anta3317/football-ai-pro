# FOOTBALL AI PRO — Starter

## Τι περιλαμβάνει
- Web dashboard με Streamlit
- Απλό baseline Poisson για 1X2, Over 2.5 και BTTS
- Fair odds και Expected Value για 1X2
- Score probability matrix

## Σημαντικό
Η έκδοση αυτή είναι πρωτότυπο εκπαιδευτικό εργαλείο. Δεν έχει ακόμη ιστορική
εκπαίδευση, calibration, live δεδομένα ή αποδεδειγμένο πλεονέκτημα. Χρησιμοποίησέ
το μόνο σε paper mode μέχρι να ολοκληρωθούν backtesting και αξιολόγηση.

## Εύκολη εκκίνηση με Streamlit Community Cloud
1. Δημιούργησε δωρεάν λογαριασμό στο GitHub.
2. Δημιούργησε νέο public repository με όνομα `football-ai-pro`.
3. Ανέβασε τα `app.py` και `requirements.txt` από αυτό το ZIP.
4. Άνοιξε το Streamlit Community Cloud και σύνδεσε το GitHub.
5. Επίλεξε το repository και το αρχείο `app.py`, και πάτησε Deploy.

## Τοπική εκκίνηση (προαιρετικά)
Εγκατάστησε Python και τρέξε:
    pip install -r requirements.txt
    streamlit run app.py

## Επόμενο βήμα
Σύνδεση δωρεάν ιστορικών αποτελεσμάτων και odds, έπειτα backtesting με
χρονολογικό διαχωρισμό. Μην προσθέσεις API keys σε public repository.
