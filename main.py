import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV
import joblib
import pickle

#-------------data processing-------------------------------------------------
# Chargement des données
df = pd.read_csv('C:\\Users\\Lenovo\\OneDrive\\Documents\\table_scoring_stage_anonyme.csv')
print(df.head())
print(df.shape)
# Display columns with their corresponding count of missing values
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])
# Supprimer les colonnes complètement vides
df = df.dropna(axis=1, how='all')
# Afficher du dataset modifié apres la suppression du
print(df.head())
# Remplacer les valeurs nulles dans la colonne 'emplyeur' par la moyenne des valeurs de cette colonne
df['EMPLOYEUR'] = df['EMPLOYEUR'].fillna(df['EMPLOYEUR'].mean())
# explore missing values post missing value fix
df.isna().sum()
# Effectuer l'encodage One-Hot pour la colonne RENOUV et SECTEUR
#df_encoded = pd.get_dummies(df, columns=['RENOUV', 'SECTEUR'])

# Encoder la colonne secteur en une colonne binaire
df['SECTEUR'] = df['SECTEUR'].map({'ETATIQUE': 1, 'PRIVE': 0})

# Encodage de la colonne renouv (si nécessaire)
df_encoded = pd.get_dummies(df, columns=['RENOUV'])

print(df_encoded)


# Enregistrer le dataset modifié dans un nouveau fichier CSV
df.to_csv('dataset-nettoye.csv', index=False)
print(df.head())


#-------------train test-------------------------------------------------

# Sélection des features (X) et du target (y) sans INTERDICT_CHEQUE
#features = ['NUM_COMPTE', 'DATE_DOSSIER', 'AGE', 'SAL_MENS_CLI', 'CHARGE_SALAIRE',
            #'SECTEUR', 'MVT_CRED1', 'MVT_CRED3', 'MVT_CRED6', 'RENOUV', 'CODE_CREDIT',
            #'MONTANT_ANTER_GLOBAL', 'DUREE', 'EMPLOYEUR']

#target = 'DEFAUT'

#X = df[features]
#Y = df[target]
# Vérification of features and target
#print(X.head())
#print(Y.head())
# Division des données en ensembles d'entraînement et de test
#X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)


# Conversion de la colonne DATE_DOSSIER en datetime
df['DATE_DOSSIER'] = pd.to_datetime(df['DATE_DOSSIER'])

# Extraction des fonctionnalités temporelles
df['ANNEE_DOSSIER'] = df['DATE_DOSSIER'].dt.year
df['MOIS_DOSSIER'] = df['DATE_DOSSIER'].dt.month
df['JOUR_DOSSIER'] = df['DATE_DOSSIER'].dt.day
df['JOUR_SEMAINE_DOSSIER'] = df['DATE_DOSSIER'].dt.dayofweek

# Suppression de la colonne DATE_DOSSIER originale
df = df.drop(columns=['DATE_DOSSIER'])

# Sélection des colonnes à normaliser
colonnes_a_normaliser = ['ANNEE_DOSSIER', 'MOIS_DOSSIER', 'JOUR_DOSSIER', 'JOUR_SEMAINE_DOSSIER', 'AGE', 'SAL_MENS_CLI', 'CHARGE_SALAIRE',
                         'MVT_CRED1', 'MVT_CRED3', 'MVT_CRED6', 'MONTANT_ANTER_GLOBAL', 'DUREE', 'EMPLOYEUR']

# Application de la normalisation min-max
scaler = MinMaxScaler()
df[colonnes_a_normaliser] = scaler.fit_transform(df[colonnes_a_normaliser])

print(df)
# Sélection des features (X) et du target (y) sans INTERDICT_CHEQUE
features = ['ANNEE_DOSSIER', 'MOIS_DOSSIER', 'JOUR_DOSSIER', 'JOUR_SEMAINE_DOSSIER', 'AGE', 'SAL_MENS_CLI', 'CHARGE_SALAIRE',
                         'MVT_CRED1', 'MVT_CRED3', 'MVT_CRED6', 'MONTANT_ANTER_GLOBAL', 'DUREE', 'EMPLOYEUR']

target = 'DEFAUT'

X = df[features]
Y = df[target]
# Sélectionner les features à concaténer avec les features encodées
features_to_concat = ['RENOUV', 'SECTEUR']

# Concaténation des features encodées avec les autres features
df_final = pd.concat([df_encoded, df[features_to_concat]], axis=1)

print(df_final)
# 2. Suréchantillonnage avec SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, Y)

# 3. Séparation en données d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# 4. Entraînement du Modèle avec ajustement du poids des classes
model = RandomForestClassifier(class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# 5. Prédiction et Évaluation
y_pred = model.predict(X_test)
print(y_pred)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

# Affichage des résultats
print(f"Accuracy: {accuracy:.2f}")
print("Confusion Matrix:")
print(conf_matrix)
print("Classification Report:")
print(class_report)

print(y_pred[:10])

"""
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# Évaluation avec le meilleur modèle
y_pred_best = best_model.predict(X_test)
print("Meilleurs hyperparamètres:", grid_search.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred_best))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_best))
print("Classification Report:\n", classification_report(y_test, y_pred_best))
"""

#  construction du fichier modele.pkl
joblib.dump(model, 'C:\\Users\\Lenovo\\PycharmProjects\\pythonProject\\copyscoring\\model.pkl')
#creation du fichier encoder.pkl
with open('encoder.pkl', 'wb') as f:
    pickle.dump({
        'SECTEUR': df['SECTEUR'],
        'RENOUV_columns': list(pd.get_dummies(df['RENOUV']).columns)
    }, f)
#creation du fichier scaler.pkl
joblib.dump(scaler, 'scaler.pkl')

print("Le scaler a été sauvegardé dans scaler.pkl")











