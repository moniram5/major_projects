
# ================================
# Smart Agriculture Crop Yield Prediction
# ================================

# Step 1: Imports

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df=pd.read_csv('crop_yield.csv')

# ================================
# Step 2: Data cleaning
# ================================
print(df.head(10))
print(df.info())
print(df.describe())
print(df.isnull().sum())


# ================================
# Step 3: Exploratory Data Analysis (EDA)
# ================================

# -------------------------
# 1. Distribution Plots
# -------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['Yield'], bins=30, kde=True, color="green")
plt.title("Distribution of Crop Yield")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['Annual_Rainfall'], bins=30, kde=True, color="blue")
plt.title("Distribution of Annual Rainfall")
plt.show()
# -------------------------
# 2. Boxplots by Category
# -------------------------
plt.figure(figsize=(12,6))
sns.boxplot(x="Crop", y="Yield", data=df)
plt.xticks(rotation=45)
plt.title("Yield Distribution by Crop")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x="Season", y="Yield", data=df)
plt.title("Yield Distribution by Season")
plt.show()
# -------------------------
# 4. Scatter Plots
# -------------------------
plt.figure(figsize=(7,5))
sns.scatterplot(x="Annual_Rainfall", y="Yield", hue="Crop", data=df, alpha=0.6)
plt.title("Rainfall vs Yield (by Crop)")
plt.show()


numeric_df = df.select_dtypes(include=[np.number])  # select only numeric columns
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.show()


# -------------------------
# 6. Trend Over Time
# -------------------------
plt.figure(figsize=(12,6))
sns.lineplot(x="Crop_Year", y="Yield", hue="Crop", data=df, marker="o", alpha=0.7)
plt.title("Crop Yield Trends Over Years")
plt.show()

# -------------------------
# 8. Seasonal Analysis
# -------------------------
plt.figure(figsize=(7,5))
sns.barplot(x="Season", y="Yield", data=df, estimator=np.mean, ci=None, palette="viridis")
plt.title("Average Yield by Season")
plt.show()

# -------------------------
# 9. State-wise Yield
# -------------------------
plt.figure(figsize=(14,6))
sns.barplot(x="State", y="Yield", data=df, estimator=np.mean, ci=None, palette="coolwarm")
plt.xticks(rotation=90)
plt.title("Average Yield by State")
plt.show()

# Top 10 states by average yield
state_yield = df.groupby("State")["Yield"].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=state_yield.index, y=state_yield.values)
plt.title("Top 10 States by Average Yield")
plt.xlabel("State (encoded)")
plt.ylabel("Average Yield")
plt.show()
df.to_csv('cleaned_crop_yield_data.csv',index=False)
# ================================
# Step 4: Data Preparation
# ================================

# Encode categorical variables (Crop, Season, State)
label_encoders = {}
for col in ["Crop", "Season", "State"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features & Target
X = df.drop(columns=["Yield"])
y = df["Yield"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ================================
# Step 5: Machine Learning Models
# ================================

def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_absolute_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return rmse, mae, r2

# Linear Regression
lin_reg = LinearRegression()
rmse, mae, r2 = evaluate_model(lin_reg, X_train, y_train, X_test, y_test)
print("\n=== Linear Regression ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rmse, mae, r2 = evaluate_model(rf, X_train, y_train, X_test, y_test)
print("\n=== Random Forest Regressor ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)

# Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
rmse, mae, r2 = evaluate_model(gb, X_train, y_train, X_test, y_test)
print("\n=== Gradient Boosting Regressor ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)

# ================================
# Step 6: Feature Importance (Tree Models)
# ================================
importances = rf.feature_importances_
features = X.columns
importance_df = pd.DataFrame({"Feature": features, "Importance": importances})
importance_df = importance_df.sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x="Importance", y="Feature", data=importance_df)
plt.title("Feature Importance - Random Forest")
plt.show()


