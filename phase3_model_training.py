import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv("Sample_Superstore.csv")

# Select required columns
df = df[['Order Date', 'Sales']]

# Convert to datetime
df['Order Date'] = pd.to_datetime(df['Order Date'])

# ==========================
# AGGREGATE TO MONTHLY SALES
# ==========================

daily_sales = df.groupby('Order Date')['Sales'].sum().reset_index()

daily_sales['Month'] = daily_sales['Order Date'].dt.to_period('M')

monthly_sales = daily_sales.groupby('Month')['Sales'].sum().reset_index()

monthly_sales['Month'] = monthly_sales['Month'].astype(str)

# ==========================
# FEATURE ENGINEERING
# ==========================

monthly_sales['Month_Num'] = pd.to_datetime(monthly_sales['Month']).dt.month
monthly_sales['Year'] = pd.to_datetime(monthly_sales['Month']).dt.year

# Lag feature (previous month sales)
monthly_sales['Lag_1'] = monthly_sales['Sales'].shift(1)

# Drop first row (lag will be NaN)
monthly_sales = monthly_sales.dropna()

# Time index (trend feature)
monthly_sales['Time'] = range(len(monthly_sales))

# ==========================
# DEFINE FEATURES & TARGET
# ==========================

X = monthly_sales[['Time', 'Month_Num', 'Year', 'Lag_1']]
y = monthly_sales['Sales']

# ==========================
# TRAIN-TEST SPLIT (Time Based)
# ==========================

split = int(len(monthly_sales) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# ==========================
# LINEAR REGRESSION MODEL
# ==========================

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

# ==========================
# RANDOM FOREST MODEL
# ==========================

rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# ==========================
# EVALUATION
# ==========================

lr_mae = mean_absolute_error(y_test, lr_predictions)
rf_mae = mean_absolute_error(y_test, rf_predictions)

print("Linear Regression MAE:", lr_mae)
print("Random Forest MAE:", rf_mae)

# ==========================
# VISUALIZATION
# ==========================

plt.figure()
plt.plot(y_test.values, label="Actual Sales")
plt.plot(lr_predictions, label="Linear Regression")
plt.plot(rf_predictions, label="Random Forest")
plt.legend()
plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Test Months")
plt.ylabel("Sales")
plt.show()
