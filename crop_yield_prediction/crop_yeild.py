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

# ================================
# Step 2: Load & Clean Data
# ================================
df = pd.read_csv('crop_yield.csv')

print(df.head(10))
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Soil dataset (must contain: State, Soil_Type, Nitrogen, Phosphorus, Potassium, pH)
soil_df = pd.read_csv('soil_data_india.csv')
print(soil_df.head())
print(soil_df.isnull().sum())

# Merge on State
df = pd.merge(df, soil_df, on="State", how="left")

print("Merged Data Sample:")
print(df.head(10))
print(df.info())
print(df.isnull().sum())
df=df.dropna()



# ================================
# Step 3: Exploratory Data Analysis (EDA)
# ================================

# 1. Distribution Plots
plt.figure(figsize=(8,5))
sns.histplot(df['Yield'], bins=30, kde=True, color="green")
plt.title("Distribution of Crop Yield")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['Annual_Rainfall'], bins=30, kde=True, color="blue")
plt.title("Distribution of Annual Rainfall")
plt.show()

# 2. Boxplots
plt.figure(figsize=(12,6))
sns.boxplot(x="Crop", y="Yield", data=df)
plt.xticks(rotation=45)
plt.title("Yield Distribution by Crop")
plt.show()

# 3. Scatter Plots
plt.figure(figsize=(7,5))
sns.scatterplot(x="Annual_Rainfall", y="Yield", hue="Crop", data=df, alpha=0.6)
plt.title("Rainfall vs Yield (by Crop)")
plt.show()

# 4. Correlation Heatmap
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.show()

# 5. Trends Over Time
plt.figure(figsize=(12,6))
sns.lineplot(x="Crop_Year", y="Yield", hue="Crop", data=df, marker="o", alpha=0.7)
plt.title("Crop Yield Trends Over Years")
plt.show()

# 6. Seasonal Analysis
plt.figure(figsize=(7,5))
sns.barplot(x="Season", y="Yield", data=df, estimator=np.mean, ci=None, palette="viridis")
plt.title("Average Yield by Season")
plt.show()

# 7. State-wise Yield (Fixing palette warning)
plt.figure(figsize=(14,6))
sns.barplot(x="State", y="Yield", hue="State", data=df, estimator=np.mean, ci=None, palette="coolwarm", legend=False)
plt.xticks(rotation=90)
plt.title("Average Yield by State")
plt.show()

# Top 10 states by average yield
state_yield = df.groupby("State")["Yield"].mean().sort_values(ascending=False).head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=state_yield.index, y=state_yield.values)
plt.title("Top 10 States by Average Yield")
plt.xlabel("State")
plt.ylabel("Average Yield")
plt.show()

plt.figure(figsize=(14,6))
sns.barplot(x="State", y="Yield", hue="Soil_Type", data=df, estimator=np.mean, ci=None)
plt.title("State-wise Yield by Soil Type")
plt.xticks(rotation=90)
plt.show()



# print("Yield Statistics:")
# print("Min:", df["Yield"].min())
# print("Max:", df["Yield"].max())
# print("Mean:", df["Yield"].mean())
# print("Median:", df["Yield"].median())
# print("Std Dev:", df["Yield"].std())


# ================================
# Step 4: Data Preparation
# ================================

# Encode categorical variables (Crop, Season, State, Soil_Type)
label_encoders = {}
for col in ["Crop", "Season", "State", "Soil_Type"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Features & Target
X = df.drop(columns=["Yield"])
y = df["Yield"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ================================
# Step 5: Machine Learning Models
# ================================

def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Correct RMSE
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Accuracy as R² percentage
    accuracy = r2 * 100

    return rmse, mae, r2, accuracy

# Linear Regression
lin_reg = LinearRegression()
rmse, mae, r2, acc = evaluate_model(lin_reg, X_train, y_train, X_test, y_test)
print("\n=== Linear Regression ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)
print("Accuracy:", f"{acc:.2f}%")

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rmse, mae, r2, acc = evaluate_model(rf, X_train, y_train, X_test, y_test)
print("\n=== Random Forest Regressor ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)
print("Accuracy:", f"{acc:.2f}%")

# Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
rmse, mae, r2, acc = evaluate_model(gb, X_train, y_train, X_test, y_test)
print("\n=== Gradient Boosting Regressor ===")
print("RMSE:", rmse)
print("MAE:", mae)
print("R²:", r2)
print("Accuracy:", f"{acc:.2f}%")

# Fit models
lin_reg.fit(X_train, y_train)
rf.fit(X_train, y_train)
gb.fit(X_train, y_train)

# Predictions
preds_lr = lin_reg.predict(X_test)
preds_rf = rf.predict(X_test)
preds_gb = gb.predict(X_test)

# ================================
# Step 6: Save Predictions 
# ================================

# Convert back encoded columns
results = X_test.copy()
results["Actual_Yield"] = y_test.values
results["Predicted_RF"] = preds_rf
results["Predicted_GB"] = preds_gb
results["Predicted_LR"] = preds_lr

# Decode categorical columns
for col in ["Crop", "Season", "State", "Soil_Type"]:
    le = label_encoders[col]
    results[col] = le.inverse_transform(results[col])

# Save to csv
results.to_csv("yield_predictions_readable.csv", index=False)
