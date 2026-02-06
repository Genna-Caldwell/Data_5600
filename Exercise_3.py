import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set a seed for reproducibility
np.random.seed(123)

# ---------------------------
# 1. Simulate predictor data
# ---------------------------

n_customers = 500  # number of observations

# Price per jar (in dollars)
price_per_jar = np.random.normal(loc=4.50, scale=0.60, size=n_customers)

# Promotion flag (1 = on promotion, 0 = no promotion)
on_promotion = np.random.binomial(n=1, p=0.35, size=n_customers)

# Loyalty program enrollment (1 = member, 0 = non‑member)
loyalty_member = np.random.binomial(n=1, p=0.55, size=n_customers)

# Household income (in thousands of dollars)
household_income_k = np.random.normal(loc=80, scale=20, size=n_customers)

# ---------------------------
# 2. Define the true model
#    and simulate sales
# ---------------------------

# Intercept: baseline weekly sales dollars
baseline_sales = 25.0

# Parameter values (different from any class example)
effect_price = -4.0          # higher price lowers sales
effect_promo = 7.0           # promotion boosts sales
effect_loyalty = 5.0         # loyalty members buy more
effect_income = 0.06         # higher income slightly increases sales

# Assume the error term is normal
error_term = np.random.normal(loc=0, scale=5.0, size=n_customers)

# Sales in dollars (continuous outcome, not units)
sales_dollars = (
    baseline_sales
    + effect_price * price_per_jar
    + effect_promo * on_promotion
    + effect_loyalty * loyalty_member
    + effect_income * household_income_k
    + error_term
)

# ---------------------------
# 3. Build the Polars DataFrame
# ---------------------------

sales_data = pl.DataFrame({
    "sales_dollars": sales_dollars,
    "price_per_jar": price_per_jar,
    "on_promotion": on_promotion,
    "loyalty_member": loyalty_member,
    "household_income_k": household_income_k
})  # [web:65][web:69]

# ---------------------------
# 4. Quick check of the data
# ---------------------------

print(sales_data.head())
print(sales_data.describe())

# ---------------------------
# 5. Visualize with 2+ plots
#    (convert to NumPy / use columns directly)
# ---------------------------

sns.set(style="whitegrid")

# Plot 1: Sales vs. price (color = promotion)
plt.figure(figsize=(7, 5))
plt.scatter(
    sales_data["price_per_jar"],
    sales_data["sales_dollars"],
    c=sales_data["on_promotion"],
    cmap="viridis"
)
plt.title("Sales dollars vs. price per jar")
plt.xlabel("Price per jar ($)")
plt.ylabel("Sales dollars (per customer)")
cbar = plt.colorbar()
cbar.set_label("On promotion (0 = no, 1 = yes)")
plt.tight_layout()
plt.show()

# Plot 2: Boxplot of sales by loyalty membership
plt.figure(figsize=(7, 5))
sales_loyal = sales_data.to_pandas()  # easy bridge to seaborn/boxplot [web:63][web:74]
sns.boxplot(
    data=sales_loyal,
    x="loyalty_member",
    y="sales_dollars"
)
plt.title("Sales dollars by loyalty membership")
plt.xlabel("Loyalty member (0 = no, 1 = yes)")
plt.ylabel("Sales dollars (per customer)")
plt.tight_layout()
plt.show()

