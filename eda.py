
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create folder for saving graphs
os.makedirs("reports/graphs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/retail_sales.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])

print("Dataset Loaded Successfully!")
print("Total Records:", len(df))


# ==================================
# GRAPH 1: DAILY SALES TREND
# ==================================

daily_sales = df.groupby('date')['sales_qty'].sum()

plt.figure(figsize=(12, 5))

plt.plot(
    daily_sales.index,
    daily_sales.values,
    marker='o',
    markersize=2
)

plt.title("Daily Retail Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales Quantity")
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_01_daily_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 1 Saved Successfully!")


# ==================================
# GRAPH 2: PRODUCT-WISE SALES
# ==================================

product_sales = df.groupby('product_id')['sales_qty'].sum()

print("\nProduct-wise Sales:")
print(product_sales)

plt.figure(figsize=(8, 5))

product_sales.plot(
    kind='bar',
    color='skyblue',
    edgecolor='black'
)

plt.title("Product-wise Total Sales")
plt.xlabel("Product ID")
plt.ylabel("Total Sales Quantity")
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_02_product_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 2 Saved Successfully!")


# ==================================
# GRAPH 3: STORE-WISE SALES
# ==================================

store_sales = df.groupby('store_id')['sales_qty'].sum()

print("\nStore-wise Sales:")
print(store_sales)

plt.figure(figsize=(8, 5))

store_sales.plot(
    kind='bar',
    color='orange',
    edgecolor='black'
)

plt.title("Store-wise Total Sales")
plt.xlabel("Store ID")
plt.ylabel("Total Sales Quantity")
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_03_store_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 3 Saved Successfully!")

print("\nAll EDA Graphs Generated and Saved!")


# ==================================
# GRAPH 4: DAY-WISE SALES ANALYSIS
# ==================================

# Extract day name from date
df['day_name'] = df['date'].dt.day_name()

# Calculate total sales by day
day_sales = df.groupby('day_name')['sales_qty'].sum()

# Arrange days in correct order
day_order = [
    'Monday',
    'Tuesday',
    'Wednesday',
    'Thursday',
    'Friday',
    'Saturday',
    'Sunday'
]

day_sales = day_sales.reindex(day_order)

print("\n========== DAY-WISE SALES ==========")
print(day_sales)

# Create bar chart
plt.figure(figsize=(10, 5))

day_sales.plot(
    kind='bar',
    color='purple',
    edgecolor='black'
)

plt.title("Day-wise Retail Sales Analysis")
plt.xlabel("Day of Week")
plt.ylabel("Total Sales Quantity")

plt.xticks(rotation=30)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

# Save graph
plt.savefig(
    "reports/graphs/graph_04_daywise_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 4 Saved Successfully!")


# ==================================
# GRAPH 5: MONTHLY SALES ANALYSIS
# ==================================

df['month'] = df['date'].dt.month_name()

monthly_sales = df.groupby('month')['sales_qty'].sum()

month_order = [
    'January', 'February', 'March',
    'April', 'May', 'June'
]

monthly_sales = monthly_sales.reindex(month_order)

print("\n========== MONTHLY SALES ==========")
print(monthly_sales)

plt.figure(figsize=(10, 5))

monthly_sales.plot(
    kind='bar',
    color='green',
    edgecolor='black'
)

plt.title("Monthly Retail Sales Analysis")
plt.xlabel("Month")
plt.ylabel("Total Sales Quantity")

plt.xticks(rotation=30)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_05_monthly_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 5 Saved Successfully!")


# ==========================================
# GRAPH 6: PRODUCT-WISE SALES BY STORE
# ==========================================

product_store_sales = df.pivot_table(
    index='product_id',
    columns='store_id',
    values='sales_qty',
    aggfunc='sum'
)

print("\n========== PRODUCT AND STORE SALES ==========")
print(product_store_sales)

product_store_sales.plot(
    kind='bar',
    figsize=(9, 5),
    edgecolor='black'
)

plt.title("Product-wise Sales Comparison by Store")
plt.xlabel("Product ID")
plt.ylabel("Total Sales Quantity")

plt.xticks(rotation=0)
plt.legend(title="Store ID")
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_06_product_store_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 6 Saved Successfully!")


# ==========================================
# GRAPH 7: AVERAGE DAILY SALES BY PRODUCT
# ==========================================

average_sales = df.groupby(
    'product_id'
)['sales_qty'].mean()

print("\n========== AVERAGE DAILY SALES ==========")
print(average_sales.round(2))

plt.figure(figsize=(8, 5))

average_sales.plot(
    kind='bar',
    color='teal',
    edgecolor='black'
)

plt.title("Average Daily Sales by Product")
plt.xlabel("Product ID")
plt.ylabel("Average Sales Quantity")

plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_07_average_product_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 7 Saved Successfully!")


# ==========================================
# GRAPH 8: SALES DISTRIBUTION ANALYSIS
# ==========================================

print("\n========== SALES DISTRIBUTION ==========")

print(df['sales_qty'].describe())

plt.figure(figsize=(9, 5))

plt.hist(
    df['sales_qty'],
    bins=20,
    color='skyblue',
    edgecolor='black'
)

plt.title("Distribution of Daily Product Sales")
plt.xlabel("Sales Quantity")
plt.ylabel("Frequency")

plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_08_sales_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 8 Saved Successfully!")


# ==========================================
# GRAPH 9: WEEKLY SALES TREND
# ==========================================

df['week'] = df['date'].dt.to_period('W')

weekly_sales = df.groupby('week')['sales_qty'].sum()

print("\n========== WEEKLY SALES ==========")
print(weekly_sales)

plt.figure(figsize=(12, 5))

plt.plot(
    weekly_sales.index.astype(str),
    weekly_sales.values,
    marker='o',
    color='red'
)

plt.title("Weekly Retail Sales Trend")
plt.xlabel("Week")
plt.ylabel("Total Sales Quantity")

plt.xticks(rotation=60)
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_09_weekly_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 9 Saved Successfully!")


# ==========================================
# GRAPH 10: SALES TREND BY STORE
# ==========================================

store_daily_sales = df.pivot_table(
    index='date',
    columns='store_id',
    values='sales_qty',
    aggfunc='sum'
)

print("\n========== STORE DAILY SALES ==========")
print(store_daily_sales.head())

plt.figure(figsize=(12, 5))

for store in store_daily_sales.columns:
    plt.plot(
        store_daily_sales.index,
        store_daily_sales[store],
        label=store
    )

plt.title("Daily Sales Trend by Store")
plt.xlabel("Date")
plt.ylabel("Sales Quantity")

plt.legend(title="Store ID")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_10_store_sales_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 10 Saved Successfully!")


# ==========================================
# GRAPH 11: PRODUCT-WISE MONTHLY SALES
# ==========================================

df['month'] = df['date'].dt.month

monthly_product_sales = df.pivot_table(
    index='month',
    columns='product_id',
    values='sales_qty',
    aggfunc='sum'
)

print("\n========== PRODUCT MONTHLY SALES ==========")
print(monthly_product_sales)

plt.figure(figsize=(11, 5))

for product in monthly_product_sales.columns:
    plt.plot(
        monthly_product_sales.index,
        monthly_product_sales[product],
        marker='o',
        label=product
    )

plt.title("Product-wise Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales Quantity")

plt.xticks(
    [1, 2, 3, 4, 5, 6],
    ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
)

plt.legend(title="Product ID")
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_11_product_monthly_sales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 11 Saved Successfully!")


# ==========================================
# GRAPH 12: SALES VOLATILITY ANALYSIS
# ==========================================

volatility = df.groupby('product_id')['sales_qty'].std()

print("\n========== SALES VOLATILITY ==========")
print(volatility.round(2))

plt.figure(figsize=(8, 5))

volatility.plot(
    kind='bar',
    color='coral',
    edgecolor='black'
)

plt.title("Sales Volatility by Product")
plt.xlabel("Product ID")
plt.ylabel("Standard Deviation of Sales")

plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_12_sales_volatility.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("Graph 12 Saved Successfully!")


# ==========================================
# GRAPH 13: PRODUCT SALES CONTRIBUTION
# ==========================================

product_contribution = df.groupby(
    'product_id'
)['sales_qty'].sum()

print("\nProduct Sales Contribution:")
print(product_contribution)

plt.figure(figsize=(8, 6))

plt.pie(
    product_contribution,
    labels=product_contribution.index,
    autopct='%1.1f%%',
    startangle=90,
    explode=[0.05, 0, 0]
)

plt.title("Product-wise Sales Contribution")

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_13_product_contribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# ==========================================
# GRAPH 14: STORE SALES CONTRIBUTION
# ==========================================

store_contribution = df.groupby(
    'store_id'
)['sales_qty'].sum()

print("\nStore Sales Contribution:")
print(store_contribution)

plt.figure(figsize=(8, 6))

plt.pie(
    store_contribution,
    labels=store_contribution.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title("Store-wise Sales Contribution")

plt.tight_layout()

plt.savefig(
    "reports/graphs/graph_14_store_contribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

