import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv('cleaned_animal_disease_prediction.csv')

# Group rare diseases as 'Other'
disease_counts = df['Disease_Prediction'].value_counts()
rare_diseases = disease_counts[disease_counts < 5].index
df['Disease_Prediction'] = df['Disease_Prediction'].apply(
    lambda x: 'Other' if x in rare_diseases else x
)

# Select features and target
features = [
    'Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4',
    'Duration', 'Appetite_Loss', 'Vomiting', 'Diarrhea', 'Coughing',
    'Labored_Breathing', 'Lameness', 'Skin_Lesions', 'Nasal_Discharge',
    'Eye_Discharge', 'Body_Temperature', 'Heart_Rate'
]
X = df[features].copy()
y = df['Disease_Prediction']

# Fill missing values with mode
X = X.fillna(X.mode().iloc[0])

# OneHot encode categorical features
categorical_cols = X.select_dtypes(include=['object']).columns
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_encoded = pd.DataFrame(ohe.fit_transform(X[categorical_cols]), columns=ohe.get_feature_names_out(categorical_cols))
X = pd.concat([X.drop(columns=categorical_cols), X_encoded], axis=1)

# Encode target
le = LabelEncoder()
y = le.fit_transform(y)

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest (best for your data)
model = RandomForestClassifier(n_estimators=300, max_depth=25, min_samples_split=5, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))

# EXAMPLE: Predict disease for a chosen set of symptoms
sample = {
    'Symptom_1': 'Vomiting',
    'Symptom_2': 'Diarrhea',
    'Symptom_3': 'Appetite_Loss',
    'Symptom_4': 'Skin_Lesions',
    'Duration': '3 days',
    'Appetite_Loss': 'Yes',
    'Vomiting': 'Yes',
    'Diarrhea': 'Yes',
    'Coughing': 'No',
    'Labored_Breathing': 'No',
    'Lameness': 'No',
    'Skin_Lesions': 'Yes',
    'Nasal_Discharge': 'No',
    'Eye_Discharge': 'No',
    'Body_Temperature': '39.5°C',
    'Heart_Rate': 120
}
sample_df = pd.DataFrame([sample])
sample_encoded = pd.DataFrame(ohe.transform(sample_df[categorical_cols]), columns=ohe.get_feature_names_out(categorical_cols))
sample_input = pd.concat([sample_df.drop(columns=categorical_cols), sample_encoded], axis=1)

prediction = model.predict(sample_input)
print("Predicted Disease (encoded):", prediction[0])
print("Predicted Disease:", le.inverse_transform([prediction[0]])[0])

