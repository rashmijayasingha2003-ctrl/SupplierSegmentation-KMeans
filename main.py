import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# set nice chart style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize']=(10,5)

# STEP 1 - Load dataset
print("Loading dataset...")

df = pd.read_csv('data/DataCoSupplyChainDataset.csv', encoding='latin1')

print(f"Dataset loaded! Shape: {df.shape}")
print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")

# STEP 2 - Bsic exploration
print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Missing Values (top 10) ---")
print(df.isnull().sum().sort_values(ascending=False).head(10))

print("\n--- Key Stats ---")
cols = ['Days for shipping (real)', 'Days for shipment (scheduled)',
        'Order Item Total', 'Order Profit Per Order']
print(df[cols].describe().round(2))

# chart 1 - Delivery Status Distribution
print("\nSaving Chart 1...")

plt.figure(figsize=(8, 5))
status_counts = df['Delivery Status'].value_counts()
colors = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12']
bars = plt.bar(status_counts.index, status_counts.values, color=colors, edgecolor='white')

for bar, val in zip(bars, status_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
             f'{val:,}', ha='center', fontsize=11, fontweight='bold')

plt.title('Delivery Status Distribution', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Delivery Status', fontsize=12)
plt.ylabel('Number of Orders', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/chart1_delivery_status.png', dpi=150)
plt.show()
print("Chart 1 saved!")

# Chart 2 - Late delivery risk by shipping mode

print("Saving Chart 2...")

plt.figure(figsize=(8, 5))
late_by_mode = df.groupby('Shipping Mode')['Late_delivery_risk'].mean() * 100

colors2 = ['#3498DB', '#E74C3C', '#2ECC71', '#9B59B6']
bars2 = plt.bar(late_by_mode.index, late_by_mode.values, color=colors2, edgecolor='white')

for bar, val in zip(bars2, late_by_mode.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold')

plt.title('Late Delivery Risk by Shipping Mode', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Shipping Mode', fontsize=12)
plt.ylabel('Late Delivery Rate (%)', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/chart2_late_by_shipping_mode.png', dpi=150)
plt.show()
print("Chart 2 saved!")

# Chart 3 -  Shipping days distribution

print("Saving Chart 3...")

plt.figure(figsize=(8, 5))
plt.hist(df['Days for shipping (real)'], bins=20,
         color='#3498DB', edgecolor='white', alpha=0.8, label='Actual Days')
plt.hist(df['Days for shipment (scheduled)'], bins=20,
         color='#E74C3C', edgecolor='white', alpha=0.6, label='Scheduled Days')

plt.title('Actual vs Scheduled Shipping Days', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Number of Days', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('outputs/chart3_shipping_days.png', dpi=150)
plt.show()
print("Chart 3 saved!")

print("\n✓ Phase 2 Complete! Check your outputs/ folder for 3 charts.")

# Phase 3: Feature Engineering & Preprocessing

from sklearn.preprocessing import LabelEncoder, StandardScaler

# STEP 1 - Engineer the key feature -  delay_gap

print("\n--- Phase 3: Feature Engineering ---")

df['delay_gap'] = df['Days for shipping (real)'] - df['Days for shipment (scheduled)']

print("delay_gap sample values:")
print(df['delay_gap'].describe().round(2))

# STEP 2 - Select feature for clustering

features = [
    'delay_gap',
    'Late_delivery_risk',
    'Order Item Total',
    'Order Profit Per Order',
    'Order Item Discount Rate',
    'Order Item Quantity'
]

print(f"\nSelected {len(features)} features for clustering:")
print(features)

# Step 3 - Drop missing values
df_clean=df[features].dropna()

print(f"\nRows before cleaning : {len(df):,}")
print(f"Rows after cleaning  : {len(df_clean):,}")
print(f"Rows removed         : {len(df) - len(df_clean):,}")

# STEP 4 - Scale the features

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean)

print(f"\nScaling done! Scaled data shape: {X_scaled.shape}")
print("Mean after scaling (should be ~0):", X_scaled.mean(axis=0).round(3))

print("\n✓ Phase 3 Complete! Data is clean and ready for clustering.")

# Pjase 4 - K-Means Clustering

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np

# STEP 1 - Elbow Method - Find the best no of clusters

print("\n--- Phase 4: K-Means Clustering ---")
print("Running elbow method...")

inertia = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    print(f"  K={k} → Inertia: {km.inertia_:.0f}")

# Plot elbow curve
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o', color='#3498DB',
         linewidth=2.5, markersize=8, markerfacecolor='#E74C3C')
plt.title('Elbow Method - Finding Optimal K', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('Inertia', fontsize=12)
plt.xticks(k_range)
plt.tight_layout()
plt.savefig('outputs/chart4_elbow_curve.png', dpi=150)
plt.show()
print("Chart 4 (Elbow Curve) saved!")

# STEP 2 - A Train K-Means with K=3
# (elbow is usually at 3 for this dataset — change if yours looks different)

print("\nTraining K-Means with K=3...")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)

# Add cluster labels back to the clean dataframe
df_clean = df_clean.copy()
df_clean['Cluster'] = kmeans.labels_ 

print(f"Clustering done!")
print(f"\nCluster sizes:")
print(df_clean['Cluster'].value_counts().sort_index())

# STEP - 3 Understand each cluster - print average values

print("\n--- Cluster Profiles (Average Values) ---")
cluster_summary = df_clean.groupby('Cluster')[features].mean().round(2)
print(cluster_summary)

# STEP 4: Name the clusters based on delay_gap and profit
cluster_names = {0: 'Loss-Making Orders',
                 1: 'Efficient Routes',
                 2: 'Bottleneck Routes'}

df_clean['Cluster_Name'] = df_clean['Cluster'].map(cluster_names)

print("\nCluster name counts:")
print(df_clean['Cluster_Name'].value_counts())

# CHART 5: Cluster sizes bar chart
plt.figure(figsize=(7, 5))
cluster_counts = df_clean['Cluster_Name'].value_counts()
colors3 = ['#2ECC71', '#E74C3C', '#F39C12']
bars3 = plt.bar(cluster_counts.index, cluster_counts.values,
                color=colors3, edgecolor='white')

for bar, val in zip(bars3, cluster_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
             f'{val:,}', ha='center', fontsize=11, fontweight='bold')

plt.title('Number of Orders per Cluster', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Cluster', fontsize=12)
plt.ylabel('Number of Orders', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/chart5_cluster_sizes.png', dpi=150)
plt.show()
print("Chart 5 (Cluster Sizes) saved!")

print("\n✓ Phase 4 Complete! K-Means clustering is done.")

# Phase 5 - Visualize & Interpret Results

from sklearn.decomposition import PCA
import numpy as np

print("\n--- Phase 5: Visualizations ---")

# Colour map for consistent cluster colours
color_map = {
    'Efficient Routes':   '#2ECC71',
    'Bottleneck Routes':  '#E74C3C',
    'Loss-Making Orders': "#F69B08"
}
colors_list = df_clean['Cluster_Name'].map(color_map)

# CHART 6: PCA Scatter Plot - see clusters in 2D

print("Saving Chart 6 (PCA Scatter)...")

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# Add tiny jitter to fix the striped pattern from discrete features
np.random.seed(42)
X_pca_jitter = X_pca + np.random.normal(0, 0.08, X_pca.shape)

plt.figure(figsize=(9, 6))
for name, color in color_map.items():
    mask = df_clean['Cluster_Name'] == name
    plt.scatter(X_pca_jitter[mask, 0], X_pca_jitter[mask, 1],
                c=color, label=name, alpha=0.3, s=8)

plt.title('Supplier Segments - PCA View (2D)', fontsize=14,
          fontweight='bold', pad=15)
plt.xlabel('PCA Component 1', fontsize=12)
plt.ylabel('PCA Component 2', fontsize=12)
plt.legend(fontsize=11, markerscale=3)
plt.tight_layout()
plt.savefig('outputs/chart6_pca_scatter.png', dpi=150)
plt.show()
print("Chart 6 saved!")

# CHART 7: Heatmap — cluster profiles at a glance

print("Saving Chart 7 (Heatmap)...")

cluster_means = df_clean.groupby('Cluster_Name')[features].mean().round(2)

plt.figure(figsize=(10, 4))
sns.heatmap(cluster_means,
            annot=True, fmt='.2f', cmap='RdYlGn',
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Average Value'})

plt.title('Cluster Feature Heatmap — Average Values per Segment',
          fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Features', fontsize=11)
plt.ylabel('Cluster', fontsize=11)
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.savefig('outputs/chart7_heatmap.png', dpi=150)
plt.show()
print("Chart 7 saved!")

# CHART 8: Bar chart — delay gap per cluster

print("Saving Chart 8 (Delay Gap)...")

plt.figure(figsize=(7, 5))
cluster_delay = df_clean.groupby('Cluster_Name')['delay_gap'].mean()
bar_colors = [color_map[n] for n in cluster_delay.index]
bars = plt.bar(cluster_delay.index, cluster_delay.values,
               color=bar_colors, edgecolor='white')

for bar, val in zip(bars, cluster_delay.values):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.02,
             f'{val:.2f} days', ha='center',
             fontsize=11, fontweight='bold')

plt.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
plt.title('Average Delay Gap by Cluster', fontsize=14,
          fontweight='bold', pad=15)
plt.xlabel('Cluster', fontsize=12)
plt.ylabel('Average Delay (days)', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/chart8_delay_gap.png', dpi=150)
plt.show()
print("Chart 8 saved!")

# CHART 9: Bar chart — profit per cluster

print("Saving Chart 9 (Profit)...")

plt.figure(figsize=(7, 5))
cluster_profit = df_clean.groupby('Cluster_Name')['Order Profit Per Order'].mean()
bar_colors2 = [color_map[n] for n in cluster_profit.index]
bars2 = plt.bar(cluster_profit.index, cluster_profit.values,
                color=bar_colors2, edgecolor='white')

for bar, val in zip(bars2, cluster_profit.values):
    offset = 3 if val >= 0 else -12
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + offset,
             f'${val:.1f}', ha='center',
             fontsize=11, fontweight='bold')

plt.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
plt.title('Average Profit per Order by Cluster', fontsize=14,
          fontweight='bold', pad=15)
plt.xlabel('Cluster', fontsize=12)
plt.ylabel('Average Profit ($)', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/chart9_profit.png', dpi=150)
plt.show()
print("Chart 9 saved!")

# Business insights summary

print("\n" + "="*55)
print("BUSINESS INSIGHTS SUMMARY")
print("="*55)
print("""
Cluster 1 — Efficient Routes (78,184 orders)
  → Arrives EARLY on average (-0.74 days)
  → Zero late delivery risk
  → Steady profit of $36 per order
  → ACTION: Expand these routes, use as benchmark

Cluster 2 — Bottleneck Routes (95,712 orders)
  → Delayed by 1.63 days on average
  → 99% late delivery risk — almost always late
  → Still profitable at $36 per order
  → ACTION: Investigate shipping mode & region,
             renegotiate supplier contracts

Cluster 0 — Loss-Making Orders (6,623 orders)
  → Moderate delay (0.65 days)
  → 57% late risk
  → Severe loss of -$360 per order
  → ACTION: Urgent review — likely cancelled/
             returned orders, fix immediately
""")
print("✓ Phase 5 Complete! 4 charts saved to outputs/")
