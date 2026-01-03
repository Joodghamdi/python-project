import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('SuperMarket Analysis.csv')

print("First 5 rows of the dataset")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nBasic Statistics")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

df.dropna(inplace=True)

df['Date'] = pd.to_datetime(df['Date'])

print("\nData Types after cleaning")
print(df.dtypes)

sns.set(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.countplot(x='Branch', data=df, palette='viridis')
plt.title('Frequency of Sales by Branch')
plt.show()

plt.figure(figsize=(8, 5))
sns.countplot(x='Customer type', data=df, palette='pastel')
plt.title('Distribution of Customer Types')
plt.show()

plt.figure(figsize=(10, 6))
sns.countplot(x='Payment', data=df, palette='coolwarm')
plt.title('Most Used Payment Methods')
plt.show()

daily_sales = df.groupby('Date')['Sales'].sum().reset_index()

plt.figure(figsize=(12, 6))
sns.lineplot(x='Date', y='Sales', data=daily_sales, marker='o', color='b')
plt.title('Total Sales Trends Over Time')
plt.xticks(rotation=45)
plt.show()

daily_rating = df.groupby('Date')['Rating'].mean().reset_index()

plt.figure(figsize=(12, 6))
sns.lineplot(x='Date', y='Rating', data=daily_rating, color='orange')
plt.title('Average Rating Trend Over Time')
plt.show()

plt.figure(figsize=(10, 6))
sns.scatterplot(x='Rating', y='Sales', data=df, hue='Branch', alpha=0.7)
plt.title('Relationship between Sales and Rating')
plt.show()

numerical_cols = df.select_dtypes(include=['float64', 'int64'])
plt.figure(figsize=(10, 8))
sns.heatmap(numerical_cols.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap of Numerical Variables')
plt.show()

plt.figure(figsize=(12, 6))
sns.boxplot(x='Product line', y='gross income', data=df, palette='Set2')
plt.title('Gross Income Distribution by Product Line')
plt.xticks(rotation=45)
plt.show()

print("\nAnswers to advanced Questions\n")


branch_revenue = df.groupby('Branch')['Sales'].sum().sort_values(ascending=False)
print("Q1: Branch Revenue:\n", branch_revenue)
print("-The branch with the highest revenue is likely due to better location or higher traffic.\n")

avg_sales_customer = df.groupby('Customer type')['Sales'].mean()
print("Q2: Average Spending by Customer Type:\n", avg_sales_customer)
if avg_sales_customer['Member'] > avg_sales_customer['Normal']:
    print("-Yes, Members spend slightly more on average.")
else:
    print("-No, Normal customers spend slightly more or it is almost equal.")
print("\n")

payment_counts = df['Payment'].value_counts()
print("Q3: Payment Method Usage:\n", payment_counts)
print(f"-The most used payment method is {payment_counts.idxmax()}. This might be due to convenience or promotions.\n")

avg_rating_product = df.groupby('Product line')['Rating'].mean().sort_values(ascending=False)
print("Q4: Average Rating by Product Line:\n", avg_rating_product)
print(f"-The product line with the highest rating is {avg_rating_product.idxmax()}.\n")

correlation_price_qty = df['Unit price'].corr(df['Quantity'])
print(f"Q5: Correlation between Unit Price and Quantity: {correlation_price_qty:.4f}")
print("-If the value is close to 0, there is no strong linear relationship.")