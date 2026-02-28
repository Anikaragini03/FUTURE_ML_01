import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("Sample_Superstore.csv")

print(df.head())

print(df.shape)
print(df.columns)

df = df[['Order Date', 'Sales']]
print(df.head())

df['Order Date'] = pd.to_datetime(df['Order Date'])
print(df.dtypes)


daily_sales = df.groupby('Order Date')['Sales'].sum().reset_index()
print(daily_sales.head())


plt.figure()
plt.plot(daily_sales['Order Date'], daily_sales['Sales'])
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.show()

daily_sales['Month'] = daily_sales['Order Date'].dt.to_period('M')
monthly_sales = daily_sales.groupby('Month')['Sales'].sum().reset_index()
monthly_sales['Month'] = monthly_sales['Month'].astype(str)
plt.figure()
plt.plot(monthly_sales['Month'], monthly_sales['Sales'])
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.show()

