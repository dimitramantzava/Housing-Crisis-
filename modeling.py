import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
import statsmodels.api as sm


logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

#ρυθμίσεις Matplotlib για σωστά ελληνικά labels
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False


#φορτωση data set

log.info(" Φόρτωση του Master Dataset...")
df = pd.read_csv('housing_crisis_master_dataset.csv')

#προετοιμασία features για το classification
features_class = ['airbnb_density', 'sqm', 'br', 'ba']
X_c = df[features_class]
y_c = df['crisis_risk']

#Train/Test (80-20)
X_train, X_test, y_train, y_test = train_test_split(X_c, y_c, test_size=0.20, random_state=42, stratify=y_c)
log.info(f"Training Samples: {len(X_train)} | Test Samples: {len(X_test)}")

#scaling των χαρακτηριστικών
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


#TRAINING STACKING CLASSIFICATION
log.info("Ορισμός των Base Μοντέλων για το Stacking...")
base_models = [
    ('rf', RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)),
    ('knn', KNeighborsClassifier(n_neighbors=7)),
    ('lda', LinearDiscriminantAnalysis()),
    ('svc', SVC(probability=True, random_state=42))
]

meta_model = LogisticRegression(random_state=42)

stacking_clf = StackingClassifier(estimators=base_models, final_estimator=meta_model, cv=5, n_jobs=-1)

log.info("Εκκίνηση εκπαίδευσης του Stacking Classifier (CV=5)...")
stacking_clf.fit(X_train_scaled, y_train)

#predictions & evaluation
y_pred = stacking_clf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n" + "="*65)
print(f"STACKING ENSEMBLE ACCURACY: {acc:.4f}")
print("="*65)
print("\nANALYTICAL CLASSIFICATION REPORT:")
print(report)
print("CONFUSION MATRIX:")
print(cm)
print("="*65 + "\n")

log.info("Υπολογισμός αντιστροφής σχέσης σε επίπεδο ακινήτου (Micro-level)...")

#ορισμός εξαρτημένης μεταβλητής στεγαστική προσιτότητα
df['housing_affordability'] = 1 / df['price_per_sqm']

#aνεξάρτητες μεταβλητές (προσθήκη σταθεράς)
X_ols = df[['airbnb_density', 'sqm']]
X_ols = sm.add_constant(X_ols)
y_ols = df['housing_affordability']

#εκπαίδευση OLS
ols_model = sm.OLS(y_ols, X_ols).fit()

print("\n" + "="*65)
print("ΔΙΟΡΘΩΜΕΝΑ ΟΙΚΟΝΟΜΕΤΡΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ (STATSMODELS OLS):")
print("="*65)
print(ols_model.summary())
print("="*65 + "\n")

#OLS (LOG SCALE DIAGRAM)
log.info("Δημιουργία και αποθήκευση του OLS διαγράμματος με Log Scale...")

area_plot_data = df.groupby('area').agg({
    'housing_affordability': 'mean',
    'airbnb_density': 'first'
}).reset_index()

plt.figure(figsize=(11, 6))

#σχεδίαση γραμμής παλινδρόμησης
sns.regplot(
    data=area_plot_data, 
    x='airbnb_density', 
    y='housing_affordability',
    scatter=False, 
    line_kws={'color': '#1d4ed8', 'linewidth': 2.5, 'label': 'Αρνητική Κλίση Παλινδρόμησης'}
)

#optical scatter plot με μεγέθη σημείων ανάλογα με το πλήθος των ακινήτων ανά περιοχή
plt.scatter(area_plot_data['airbnb_density'], area_plot_data['housing_affordability'], 
            s=150, color='#e05656', alpha=0.9, edgecolors='black', zorder=3, label='Μέσος Όρος Περιοχής')

#μετατροπή άξονα X σε λογαριθμική κλίμακα για να απλώσουν οι δήμοι
plt.xscale('log')

for i, txt in enumerate(area_plot_data['area']):
    plt.annotate(
        txt, 
        (area_plot_data['airbnb_density'].iloc[i], area_plot_data['housing_affordability'].iloc[i]),
        xytext=(10, -5), 
        textcoords='offset points', 
        fontsize=10, 
        weight='bold'
    )

plt.title('Οικονομετρικό Μοντέλο: Πώς η Τουριστική Πίεση Μειώνει την Προσιτότητα Στέγασης', fontsize=13, weight='bold', pad=15)
plt.xlabel('Τουριστική Ανάπτυξη (Πλήθος Ενεργών Αγγελιών Airbnb - Λογαριθμική Κλίμακα)', fontsize=11)
plt.ylabel('Δείκτης Στεγαστικής Προσιτότητας (1 / Τιμή ανά τ.μ.)', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5, which="both")
plt.legend()
plt.tight_layout()

output_plot = 'inverse_rent_airbnb_relationship.png'
plt.savefig(output_plot, dpi=300)
log.info(f"Το OLS γράφημα αποθηκεύτηκε ως '{output_plot}'!")


#FUTURE SCENARIO SIMULATION & RISK STRATIFICATION (+18 ΜΗΝΕΣ)

log.info("Εκκίνηση Μοντέλου Προσομοίωσης Μελλοντικών Τιμών (Forecasting)...")

#one hot encoding για τις περιοχές ώστε ο regressor να μάθει τα local premiums
df_encoded = pd.get_dummies(df, columns=['area'], drop_first=False)
area_cols = [col for col in df_encoded.columns if col.startswith('area_')]

features_reg = ['airbnb_density', 'sqm', 'br', 'ba'] + area_cols
X_r = df_encoded[features_reg]
y_r = df_encoded['price_per_sqm']

#εκπαίδευση του regressor
regressor_sqm = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
regressor_sqm.fit(X_r, y_r)

#+20% αύξηση στα Airbnb τους επόμενους 18 μήνες
X_future = X_r.copy()
X_future['airbnb_density'] = X_future['airbnb_density'] * 1.20 


df['predicted_future_price_per_sqm'] = regressor_sqm.predict(X_future)
future_summary = df.groupby('area').agg({
    'price_per_sqm': 'mean',
    'predicted_future_price_per_sqm': 'mean',
    'crisis_risk': 'mean' 
}).reset_index()

#υπολογισμός ποσοστιαίας μεταβολής
future_summary['price_change_pct'] = ((future_summary['predicted_future_price_per_sqm'] - future_summary['price_per_sqm']) / future_summary['price_per_sqm']) * 100

#κατάταξη περιοχών σε επίπεδα κινδύνου στεγαστικής κρίσης
def assign_risk_level(ratio):
    if ratio >= 0.50: return '🔴 ΥΨΗΛΟΣ ΚΙΝΔΥΝΟΣ (Critical)'
    elif ratio >= 0.20: return '🟡 ΜΕΣΑΙΟΣ ΚΙΝΔΥΝΟΣ (Warning)'
    else: return '🟢 ΧΑΜΗΛΟΣ ΚΙΝΔΥΝΟΣ (Stable)'

future_summary['Risk_Level'] = future_summary['crisis_risk'].apply(assign_risk_level)
future_summary = future_summary.sort_values(by='predicted_future_price_per_sqm', ascending=False)

print("\n" + "="*95)
print("ΠΡΟΒΛΕΨΗ ΕΞΕΛΙΞΗΣ & ΕΠΙΠΕΔΑ ΚΙΝΔΥΝΟΥ ΑΝΑ ΠΕΡΙΟΧΗ (ΟΡΙΖΟΝΤΑΣ 18 ΜΗΝΩΝ, ΣΕΝΑΡΙΟ +20% AIRBNB):")
print("="*95)
print(future_summary[['area', 'price_per_sqm', 'predicted_future_price_per_sqm', 'price_change_pct', 'Risk_Level']].to_string(index=False, formatters={
    'price_per_sqm': '{:.2f} €'.format,
    'predicted_future_price_per_sqm': '{:.2f} €'.format,
    'price_change_pct': '{:+.2f}%'.format
}))
print("="*95 + "\n")


# ΟΠΤΙΚΟΠΟΙΗΣΗ 
log.info(" Δημιουργία και αποθήκευση του Bar Chart μελλοντικών τιμών...")
plt.figure(figsize=(12, 6))
x_axis = np.arange(len(future_summary))

plt.bar(x_axis - 0.2, future_summary['price_per_sqm'], 0.4, label='Τρέχουσα Μέση Τιμή/τ.μ.', color='#4f46e5')
plt.bar(x_axis + 0.2, future_summary['predicted_future_price_per_sqm'], 0.4, label='Προβλεπόμενη Τιμή/τ.μ. (+18 Μήνες)', color='#dc2626')

plt.xticks(x_axis, future_summary['area'], rotation=15, weight='bold')
plt.ylabel('Μέση Τιμή ανά Τετραγωνικό Μέτρο (€/τ.μ.)', fontsize=11)
plt.title('Προσομοίωση Τιμών Ενοικίασης ανά τ.μ. βάσει της Τουριστικής Ανάπτυξης', fontsize=13, weight='bold', pad=15)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

output_future_plot = 'future_price_forecasting.png'
plt.savefig(output_future_plot, dpi=300)
log.info(f"Το γράφημα πρόβλεψης αποθηκεύτηκε ως '{output_future_plot}'")

plt.show()