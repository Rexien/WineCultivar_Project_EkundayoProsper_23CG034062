import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Load the Wine dataset
wine = load_wine()
df = pd.DataFrame(data=wine.data, columns=wine.feature_names)
df['cultivar'] = wine.target

# 2. Select 6 features including 'alcohol', 'flavanoids', 'color_intensity', 'hue', 'proline', 'magnesium'
selected_features = ['alcohol', 'flavanoids', 'color_intensity', 'hue', 'proline', 'magnesium']
X = df[selected_features]
y = df['cultivar']

# 3. Data Preprocessing
# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train the model (Random Forest Classifier)
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train_scaled, y_train)

# 5. Evaluate the model
y_pred = rf_classifier.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=wine.target_names)

print(f"Accuracy: {accuracy}")
print("Classification Report:")
print(report)

# 6. Save the model and scaler
# We need to save the scaler too because we need to scale the input in the web app
joblib.dump(rf_classifier, 'wine_cultivar_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Model and Scaler saved to disk.")
