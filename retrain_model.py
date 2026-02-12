import pandas as pd
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Load the dataset
df = pd.read_csv('dreaddit-train.csv', encoding='ISO-8859-1')

# Select features for the model (using the same features that were likely used originally)
# Based on the dataset, we'll use numerical features that are relevant for stress detection
feature_columns = [
    'social_karma', 'syntax_ari', 'lex_liwc_WC', 'lex_liwc_Analytic', 'lex_liwc_Clout',
    'lex_liwc_Authentic', 'lex_liwc_Tone', 'lex_liwc_WPS', 'lex_liwc_Sixltr', 'lex_liwc_Dic',
    'lex_liwc_function', 'lex_liwc_pronoun', 'lex_liwc_ppron', 'lex_liwc_i', 'lex_liwc_we',
    'lex_liwc_you', 'lex_liwc_shehe', 'lex_liwc_they', 'lex_liwc_ipron', 'lex_liwc_article',
    'lex_liwc_prep', 'lex_liwc_auxverb', 'lex_liwc_adverb', 'lex_liwc_conj', 'lex_liwc_negate',
    'lex_liwc_verb', 'lex_liwc_adj', 'lex_liwc_compare', 'lex_liwc_interrog', 'lex_liwc_number',
    'lex_liwc_quant', 'lex_liwc_affect', 'lex_liwc_posemo', 'lex_liwc_negemo', 'lex_liwc_anx',
    'lex_liwc_anger', 'lex_liwc_sad', 'sentiment'
]

# Prepare the data
X = df[feature_columns].fillna(0)  # Fill NaN values with 0
y = df['label'].map({0: 'Absence', 1: 'Presence'})  # Map labels to match original model

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features (keep the same interface for app integration)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def evaluate(model, name):
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='binary', pos_label='Presence'
    )
    cm = confusion_matrix(y_test, y_pred, labels=['Absence', 'Presence'])
    return {
        "name": name,
        "model": model,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
    }

models = [
    ("KNN(k=5)", KNeighborsClassifier(n_neighbors=5)),
    ("LogisticRegression", LogisticRegression(max_iter=2000, class_weight='balanced')),
    ("LinearSVC", LinearSVC(class_weight='balanced')),
    ("RandomForest", RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')),
]

results = [evaluate(model, name) for name, model in models]
results.sort(key=lambda r: r["f1"], reverse=True)
best = results[0]

print("Model comparison (sorted by F1):")
for r in results:
    print(
        f"- {r['name']}: acc={r['accuracy']:.4f}, "
        f"prec={r['precision']:.4f}, rec={r['recall']:.4f}, f1={r['f1']:.4f}"
    )

print("Best model:", best["name"])
print("Confusion matrix (rows=true, cols=pred) [Absence, Presence]:")
print(best["confusion_matrix"])

# Save the best model
with open('stresslevel.pkl', 'wb') as f:
    pickle.dump(best["model"], f)

# Save the scaler for future use
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Best model saved successfully!")
print("Note: This model expects scaled Dreaddit features, not the 4-input UI form.")