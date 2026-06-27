import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ===========================
# Load Dataset
# ===========================

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset Loaded Successfully!")

# ===========================
# Data Cleaning
# ===========================

# Remove Customer ID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to Numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove Missing Values
df.dropna(inplace=True)

# ===========================
# Encode Categorical Columns
# ===========================

label_encoders = {}

for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

print("\nCategorical Columns Encoded Successfully!")

# Check if any object column remains
print("\nRemaining Object Columns:")
print(df.select_dtypes(include="object").columns)

# ===========================
# Features & Target
# ===========================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ===========================
# Train Test Split
# ===========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ===========================
# Feature Scaling
# ===========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed!")

# ===========================
# Train Random Forest Model
# ===========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# ===========================
# Model Accuracy
# ===========================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy : {accuracy*100:.2f}%")

# ===========================
# Prediction Demo
# ===========================

print("\n====================================")
print(" Telecom Customer Churn Prediction ")
print("====================================")

choice = input("\nPredict first test customer? (y/n): ")

if choice.lower() == "y":

    prediction = model.predict([X_test[0]])

    if prediction[0] == 1:
        print("\nPrediction : Customer is likely to CHURN")
    else:
        print("\nPrediction : Customer is likely to STAY")

print("\nApplication Finished Successfully!")