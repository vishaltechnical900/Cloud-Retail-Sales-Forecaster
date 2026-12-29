
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load original dataset
df = pd.read_csv("data/retail_sales.csv")

# Calculate Q1 and Q3
Q1 = df["sales_qty"].quantile(0.25)
Q3 = df["sales_qty"].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

# Calculate lower and upper limits
lower_limit = Q1 - (1.5 * IQR)
upper_limit = Q3 + (1.5 * IQR)

# Find potential outliers
outliers = df[
    (df["sales_qty"] < lower_limit) |
    (df["sales_qty"] > upper_limit)
]

# Print results
print("========== OUTLIER DETECTION ==========")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

print("\nTotal Records:", len(df))
print("Total Outliers:", len(outliers))
print("\nOutlier Records:")
print(outliers)

# Create boxplot
os.makedirs("reports/graphs", exist_ok=True)

plt.figure(figsize=(9, 5))
plt.boxplot(df["sales_qty"])
plt.title("Sales Quantity - Outlier Detection")
plt.ylabel("Sales Quantity")
plt.grid(True)

plt.savefig(
    "reports/graphs/outlier_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()
