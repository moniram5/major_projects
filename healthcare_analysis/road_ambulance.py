import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier

# -----------------------------
# 1.Load Data & data cleaning
# -----------------------------

df = pd.read_csv("road_accident_data.csv")

#print(df.head(10))
#print(df.info())
#print(df.describe())
#print(df.isnull().sum())


# Convert Date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Handle missing values
df = df.dropna(subset=["Time_Taken_for_Emergency_Response"])
num_cols = df.select_dtypes(include=["float64", "int64"]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=["object"]).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove unrealistic values
df = df[df["Vehicle_Speed"] > 0]


# -----------------------------
# 2. Distribution of response times
# -----------------------------
plt.figure(figsize=(10,6))
sns.histplot(df["Time_Taken_for_Emergency_Response"], bins=30, kde=True, color='green')
plt.title("Distribution of Emergency Response Time")
plt.xlabel("Time Taken for Emergency Response (minutes)")
plt.ylabel("Count")
plt.show()

# -----------------------------
# 3. Response time by state
# -----------------------------
plt.figure(figsize=(12,6))
state_avg = (
    df.groupby("State")["Time_Taken_for_Emergency_Response"]
      .mean()
      .sort_values(ascending=False)
      .head(10)   #take only top 10
)

sns.barplot(x=state_avg.index, y=state_avg.values, palette="viridis")
plt.title("Top 10 States with Highest Average Response Time")
plt.xlabel("State")
plt.ylabel("Average Response Time (minutes)")
plt.xticks(rotation=45)
plt.show()


# -----------------------------
# 4. Response time vs. Weather Conditions
# -----------------------------
plt.figure(figsize=(12,6))
weather_avg = df.groupby("Weather_Conditions")["Time_Taken_for_Emergency_Response"].mean().sort_values(ascending=False)
sns.barplot(x=weather_avg.index, y=weather_avg.values, palette="coolwarm")
plt.title("Average Response Time by Weather Condition")
plt.xlabel("Weather Condition")
plt.ylabel("Average Response Time (minutes)")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# 5. Response time vs. Distance to Nearest Hospital
# -----------------------------
plt.figure(figsize=(10,6))
sns.scatterplot(x="Distance_to_Nearest_Hospital", y="Time_Taken_for_Emergency_Response", data=df, alpha=0.7)
plt.title("Response Time vs Distance to Nearest Hospital")
plt.xlabel("Distance to Nearest Hospital (km)")
plt.ylabel("Time Taken for Emergency Response (minutes)")
plt.show()

# -----------------------------
# 6. Correlation Heatmap
# -----------------------------
plt.figure(figsize=(12,8))
corr = df.select_dtypes(include=['number']).corr()   # only numeric cols
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


df.to_csv('cleaned_road_accident_data.csv',index=False)

# Encode categorical variables
encoder = LabelEncoder()
for col in cat_cols:
    df[col] = encoder.fit_transform(df[col])

# -----------------------------
# Feature Engineering
# -----------------------------
df["Hour"] = df["Date"].dt.hour
df["Month"] = df["Date"].dt.month
df["Weekday"] = df["Date"].dt.weekday  # Monday=0

# Prepare features and targets
X = df.drop(columns=["ID", "Date", "Time_Taken_for_Emergency_Response"])
y_reg = df["Time_Taken_for_Emergency_Response"]  # Regression target
y_clf = (df["Time_Taken_for_Emergency_Response"] >= 15).astype(int)  # Classification target

# Train-test split
X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================
# Regression Models
# =============================
# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train_reg)
y_pred_lr = lr_model.predict(X_test_scaled)

print("=== Linear Regression ===")
print("MAE:", mean_absolute_error(y_test_reg, y_pred_lr))
print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, y_pred_lr)))
print("R²:", r2_score(y_test_reg, y_pred_lr))
print("-"*50)

# Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train_scaled, y_train_reg)
y_pred_rf = rf_model.predict(X_test_scaled)

print("=== Random Forest Regression ===")
print("MAE:", mean_absolute_error(y_test_reg, y_pred_rf))
print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, y_pred_rf)))
print("R²:", r2_score(y_test_reg, y_pred_rf))
print("-"*50)

# =============================
# Classification Models
# =============================
# Logistic Regression (balanced)
log_model = LogisticRegression(max_iter=1000, class_weight="balanced")
log_model.fit(X_train_scaled, y_train_clf)
y_pred_log = log_model.predict(X_test_scaled)

print("=== Logistic Regression (Balanced) ===")
print("Accuracy:", accuracy_score(y_test_clf, y_pred_log))
print("Confusion Matrix:\n", confusion_matrix(y_test_clf, y_pred_log))
print("Classification Report:\n", classification_report(y_test_clf, y_pred_log))
print("-"*50)

# Random Forest Classifier (balanced)
rf_clf_model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
rf_clf_model.fit(X_train_scaled, y_train_clf)
y_pred_rf_clf = rf_clf_model.predict(X_test_scaled)

print("=== Random Forest Classifier (Balanced) ===")
print("Accuracy:", accuracy_score(y_test_clf, y_pred_rf_clf))
print("Confusion Matrix:\n", confusion_matrix(y_test_clf, y_pred_rf_clf))
print("Classification Report:\n", classification_report(y_test_clf, y_pred_rf_clf))
print("-"*50)

# XGBoost Classifier
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)
xgb.fit(X_train_scaled, y_train_clf)
y_pred_xgb = xgb.predict(X_test_scaled)

print("=== XGBoost Classifier ===")
print("Accuracy:", accuracy_score(y_test_clf, y_pred_xgb))
print("Confusion Matrix:\n", confusion_matrix(y_test_clf, y_pred_xgb))
print("Classification Report:\n", classification_report(y_test_clf, y_pred_xgb))
