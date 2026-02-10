import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Load the dataset
# Ensure the file is named 'data.csv' in your folder
df = pd.read_csv('data.csv')

# 2. Select the specific columns found in your CSV
# Note the mix of Capital and lowercase names
features = ['Nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'ph', 'rainfall']
X = df[features]
y = df['label']

# 3. Split and Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 4. Save the model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Success! 'model.pkl' has been created based on your specific CSV structure.")