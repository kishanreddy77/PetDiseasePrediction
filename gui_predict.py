import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
import os
import requests

# --- Gemini AI function (fixed endpoint!) ---
def get_treatment_advice(disease_name):
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent"
    api_key = "AIzaSyA-CiohJilY22rA33XGazKoYisE0Sr1ZMI"
    prompt = f"As a veterinary expert, give clear, practical, step-by-step advice for treating or managing '{disease_name}' in pets. List main measures, what to do at home, and when to call a vet. Keep it clear and focused for a pet owner in India."
    payload = {
        "contents":[{
            "parts":[{"text": prompt}]
        }]
    }
    params = {"key": api_key}
    try:
        response = requests.post(url, params=params, json=payload, timeout=10)
        response.raise_for_status()
        content = response.json()
        gemini_reply = content.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        if not gemini_reply: gemini_reply = "No advice found for this disease."
    except Exception as e:
        gemini_reply = f"Error getting treatment info: {e}"
    return gemini_reply

# --- Model/data setup ---
df = pd.read_csv('cleaned_animal_disease_prediction.csv')
extra_features = []
if 'Animal_Type' in df.columns:
    extra_features.append('Animal_Type')
if 'Breed' in df.columns:
    extra_features.append('Breed')
features = extra_features + [
    'Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4',
    'Duration', 'Appetite_Loss', 'Vomiting', 'Diarrhea', 'Coughing',
    'Labored_Breathing', 'Lameness', 'Skin_Lesions', 'Nasal_Discharge',
    'Eye_Discharge', 'Body_Temperature', 'Heart_Rate'
]
categorical_cols = [f for f in features if df[f].dtype == 'object' or (f == 'Heart_Rate' and str(df[f].dtype) == 'O')]
disease_counts = df['Disease_Prediction'].value_counts()
rare_diseases = disease_counts[disease_counts < 5].index
df['Disease_Prediction'] = df['Disease_Prediction'].apply(lambda x: 'Other' if x in rare_diseases else x)
X = df[features].copy()
X = X.fillna(X.mode().iloc[0])
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_encoded = pd.DataFrame(ohe.fit_transform(X[categorical_cols]), columns=ohe.get_feature_names_out(categorical_cols), index=X.index)
X = pd.concat([X.drop(columns=categorical_cols), X_encoded], axis=1)
le = LabelEncoder()
y = le.fit_transform(df['Disease_Prediction'])
model = RandomForestClassifier(n_estimators=300, max_depth=25, min_samples_split=5, random_state=42)
model.fit(X, y)
options = {feature: sorted(df[feature].dropna().unique().tolist()) for feature in features}
if 'Heart_Rate' in options:
    options['Heart_Rate'] = [str(int(x)) for x in sorted(df['Heart_Rate'].dropna().unique())]

# --- GUI Setup ---
root = tk.Tk()
root.title("🐾 Pet Disease Predictor Pro")
width = 600
height = 240
root.geometry(f"{width}x{height}")
root.config(bg='#262626')
style = ttk.Style()
style.theme_use('clam')
style.configure('TLabel', background='#262626', foreground='#FFCB05', font=('Segoe UI', 12))
style.configure('TCombobox', fieldbackground='#FFFFFF', background='#B6B6B6')
style.configure('TButton', background='#4186f6', foreground='#FFFFFF', font=('Segoe UI', 13, 'bold'))
style.map('TButton', background=[('active', '#FFCB05')], foreground=[('active', '#22222A')])

ttk.Label(root, text="🐕 Pet Disease Prediction System", font=('Segoe UI', 18, 'bold')).pack(pady=(12,2))
ttk.Label(root, text="Select all features & click Predict Disease.").pack(pady=(0,7))

canvas_frame = tk.Frame(root, bg='#262626')
canvas_frame.pack(fill="both", expand=True)
canvas = tk.Canvas(canvas_frame, borderwidth=0, background="#262626", height=110)
scrollbar = tk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
inner_frame = tk.Frame(canvas, bg='#262626')
inner_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)
canvas.create_window((0, 0), window=inner_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)
canvas.grid(row=0, column=0, sticky='nsew')
scrollbar.grid(row=0, column=1, sticky='ns')
canvas_frame.grid_rowconfigure(0, weight=1)
canvas_frame.grid_columnconfigure(0, weight=1)

entry_vars = {}
for idx, feature in enumerate(features):
    label = ttk.Label(inner_frame, text=feature + ":", font=('Segoe UI', 12))
    label.grid(row=idx, column=0, sticky='w', padx=3, pady=6)
    if feature in options:
        combo = ttk.Combobox(inner_frame, values=options[feature], width=24)
        combo.grid(row=idx, column=1, padx=3, pady=6)
        combo.set(options[feature][0] if options[feature] else "")
        entry_vars[feature] = combo
    else:
        entry = ttk.Entry(inner_frame, width=21)
        entry.grid(row=idx, column=1, padx=3, pady=6)
        entry_vars[feature] = entry

def predict():
    for feat in features:
        if hasattr(entry_vars[feat], 'get'):
            value = entry_vars[feat].get()
            if value == '':
                messagebox.showerror("Missing Data", f"Please select/enter a value for '{feat}'.")
                return
    try:
        input_data = {f: entry_vars[f].get() for f in features}
        sample_df = pd.DataFrame([input_data])
        sample_encoded = pd.DataFrame(ohe.transform(sample_df[categorical_cols]), columns=ohe.get_feature_names_out(categorical_cols))
        sample_input = pd.concat([sample_df.drop(columns=categorical_cols), sample_encoded], axis=1)
        probs = model.predict_proba(sample_input)[0]
        top3_indices = probs.argsort()[-3:][::-1]
        top3_labels = le.inverse_transform(top3_indices)
        top3_probs = [f"{label}: {100*probs[i]:.1f}%" for label, i in zip(top3_labels, top3_indices)]
        main_pred = top3_labels[0]
        result_lbl.config(text="Top predictions:\n" + "\n".join(top3_probs), background='#19376D', font=('Segoe UI', 13, 'bold'))
        log = pd.DataFrame([input_data | {"Top3Prediction": "; ".join(top3_probs)}])
        if not os.path.exists("prediction_log.csv"):
            log.to_csv("prediction_log.csv", index=False)
        else:
            log.to_csv("prediction_log.csv", mode='a', header=False, index=False)
        advice_lbl.config(text="Fetching treatment advice...", background="#2D6296", fg="#FCF6BD")
        root.update()
        advice = get_treatment_advice(main_pred)
        advice_lbl.config(text="Advice for '{}':\n{}".format(main_pred, advice), background="#295780", fg="#FCF6BD", font=("Segoe UI", 11, "italic"), wraplength=width-60, justify="left")
    except Exception as e:
        messagebox.showerror("Error", str(e))

def clear_fields():
    for feat in features:
        if feat in options and hasattr(entry_vars[feat],'set'):
            entry_vars[feat].set(options[feat][0])
        else:
            entry_vars[feat].delete(0, tk.END)
    result_lbl.config(text="", background='#262626')
    advice_lbl.config(text="", background='#262626')

# --- Auto-fill Demo Function & Button ---
def autofill_sample():
    sample = {
        "Animal_Type": "Dog",
        "Breed": "Labrador",
        "Symptom_1": "Fever",
        "Symptom_2": "Lethargy",
        "Symptom_3": "Appetite Loss",
        "Symptom_4": "Vomiting",
        "Duration": "3 days",
        "Appetite_Loss": "Yes",
        "Vomiting": "Yes",
        "Diarrhea": "No",
        "Coughing": "No",
        "Labored_Breathing": "No",
        "Lameness": "No",
        "Skin_Lesions": "No",
        "Nasal_Discharge": "No",
        "Eye_Discharge": "No",
        "Body_Temperature": "39.5C",
        "Heart_Rate": "120"
    }
    for k, v in sample.items():
        if k in entry_vars:
            try:
                entry_vars[k].set(v)
            except Exception:
                entry_vars[k].delete(0, tk.END)
                entry_vars[k].insert(0, v)

btnframe = tk.Frame(root, bg="#262626")
btnframe.pack(pady=(6,0))
predict_btn = ttk.Button(btnframe, text="Predict Disease", command=predict)
predict_btn.grid(row=0, column=0, padx=7)
clear_btn = ttk.Button(btnframe, text="Clear All", command=clear_fields)
clear_btn.grid(row=0, column=1, padx=7)
autofill_btn = ttk.Button(btnframe, text="Auto-fill Demo", command=autofill_sample)
autofill_btn.grid(row=0, column=2, padx=7)
result_lbl = tk.Label(root, text="", bg='#262626', fg="#FFCB05", font=('Segoe UI', 13, 'bold'))
result_lbl.pack(pady=(5,5))
advice_lbl = tk.Label(root, text="", bg='#262626', fg="#FCF6BD", font=('Segoe UI', 11, "italic"), wraplength=width-60, justify="left")
advice_lbl.pack(pady=(4,8))
footer = ttk.Label(root, text="Made by kishan, kanishk, pawan  • All predictions saved", font=('Segoe UI', 10, 'italic'))
footer.pack(side='bottom', pady=4)

root.mainloop()
