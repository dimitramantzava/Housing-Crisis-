import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)


#IQR METHOD

def remove_outliers_iqr(df, group_col, target_col):
    cleaned_df = pd.DataFrame()
    for name, group in df.groupby(group_col):
        q1 = group[target_col].quantile(0.25)
        q3 = group[target_col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        filtered_group = group[(group[target_col] >= lower_bound) & (group[target_col] <= upper_bound)]
        cleaned_df = pd.concat([cleaned_df, filtered_group], axis=0)
    return cleaned_df


#CLEANING DATA SPITOGATOS

log.info(" Φόρτωση και καθαρισμός δεδομένων Spitogatos...")
df_spitogatos = pd.read_csv('spitogatos_rentals_20260628.csv') 

df_spitogatos['br'] = df_spitogatos.groupby('area')['br'].transform(lambda x: x.fillna(x.median() if not x.isna().all() else 1))
df_spitogatos['ba'] = df_spitogatos.groupby('area')['ba'].transform(lambda x: x.fillna(x.median() if not x.isna().all() else 1))
df_spitogatos['br'] = df_spitogatos['br'].fillna(1)
df_spitogatos['ba'] = df_spitogatos['ba'].fillna(1)

df_spit_clean = remove_outliers_iqr(df_spitogatos, 'area', 'price_eur')
log.info(f" Αρχικές εγγραφές Spitogatos: {len(df_spitogatos)} | Μετά το Outlier Cleaning: {len(df_spit_clean)}")


#MAPPING DATA AIRBNB

log.info(" Φόρτωση και advanced ομαδοποίηση δεδομένων Airbnb...")
df_airbnb = pd.read_csv('airbnb_data.csv') 

df_airbnb.rename(columns={'neighbourhood': 'raw_area'}, inplace=True)

#καθαρισμός των strings για εύκολο matching
df_airbnb['clean_area'] = df_airbnb['raw_area'].astype(str).str.lower().str.replace(', greece', '').str.strip()


def map_airbnb_to_master(val):
    if pd.isna(val) or not isinstance(val, str):
        return 'Αθήνα Κέντρο'
        
    #ΖΩΓΡΑΦΟΥ
    if 'zografou' in val: return 'Ζωγράφου'
    #ΚΑΛΛΙΘΕΑ & ΤΑΥΡΟΣ
    if 'kallithea' in val or 'tavros' in val: return 'Καλλιθέα'
    #ΝΕΑ ΣΜΥΡΝΗ
    if 'nea smirni' in val or 'nea smyrni' in val: return 'Νέα Σμύρνη'
    
    #ΑΘΗΝΑ ΚΕΝΤΡΟ
    center_keywords = [
        'koukaki', 'αθήνα', 'αθηνα', 'athens', 'athina', 'lykavittos', 'kerameikos', 'kerameikog',
        'acropolis', 'ampelokipi', 'ampelokipoi', 'sepolia', 'petralona', 'kolonaki', 'kypseli',
        'kipseli', 'mets', 'monastiraki', 'neos kosmos', 'victoria', 'metaxourgeio', 'metaxourgiou',
        'platia amerikis', 'pangrati', 'pagrati', 'panormou', 'plaka', 'thissio', 'thisio', 'thiseio',
        'gazi', 'psiri', 'psyrri', 'makrigianni', 'makriyianni', 'ερυθρος', 'πλάκα', 'γάζι', 'κυψέλη',
        'παγκράτι', 'αμπελόκηποι', 'νέος κόσμος'
    ]
    if any(kw in val for kw in center_keywords): return 'Αθήνα Κέντρο'
    
    #ΓΥΡΩ ΔΗΜΟΙ
    if 'dafni' in val or 'δάφνη' in val: return 'Αθήνα Κέντρο'
    if 'vyronas' in val or 'vironas' in val: return 'Αθήνα Κέντρο'
    if 'kaisariani' in val or 'kesariani' in val: return 'Αθήνα Κέντρο'
    if 'galatsi' in val or 'galatzi' in val: return 'Αθήνα Κέντρο'
    if 'imittos' in val: return 'Αθήνα Κέντρο'
    
    if val in ['greece', 'attica', 'attiki', 'attik', 'at tiki', 'atiiki', 'attika', 'attic', 'kentrikos tomeas athinon', 'at h\u00e8nes']: 
        return 'Αθήνα Κέντρο'
    
    return 'Αθήνα Κέντρο' #fallback αντί για unknown για να μη χάνουμε listings

df_airbnb['area'] = df_airbnb['clean_area'].apply(map_airbnb_to_master)

#υπολογισμός πυκνότητας
airbnb_density = df_airbnb.groupby('area').size().reset_index(name='airbnb_density')


#MERGE
log.info("Εκτέλεση Merge με τα νέα, καθαρά counts...")
df_final = pd.merge(df_spit_clean, airbnb_density, on='area', how='left')
df_final['airbnb_density'] = df_final['airbnb_density'].fillna(0)

sqm_price_threshold = df_final['price_per_sqm'].quantile(0.70)
df_final['crisis_risk'] = np.where(df_final['price_per_sqm'] >= sqm_price_threshold, 1, 0)


df_final.to_csv('housing_crisis_master_dataset.csv', index=False, encoding='utf-8-sig')
log.info("Το Master Dataset ενημερώθηκε επιτυχώς με τα σωστά Airbnb counts!")