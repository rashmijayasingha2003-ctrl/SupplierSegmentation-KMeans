# Supplier Segmentation - Streamlit Dashboard

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

# Page Configuration

st.set_page_config(
    page_title="Supplier Segmentation Dashboard",
     page_icon="🚚",
     layout="wide",
    initial_sidebar_state="expanded" #show sidebar when open the Dashboard
  
)


# Load Data & Run Clustering (cached - runs only once)

@st.cache_data
def load_and_cluster():
    df = pd.read_csv('data/DataCoSupplyChainDataset.csv', encoding='latin1')
    df['delay_gap'] = (df['Days for shipping (real)']
                       - df['Days for shipment (scheduled)'])

    features = [
        'delay_gap', 'Late_delivery_risk', 'Order Item Total',
        'Order Profit Per Order', 'Order Item Discount Rate',
        'Order Item Quantity'
    ]

    df_clean = df[features].dropna().copy()

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    df_clean['Cluster'] = kmeans.labels_
    cluster_names = {
        0: 'Loss-Making Orders',
        1: 'Efficient Routes',
        2: 'Bottleneck Routes'
    }
    df_clean['Cluster_Name'] = df_clean['Cluster'].map(cluster_names)

    return df, df_clean

df, df_clean = load_and_cluster()

# Sidebar

st.sidebar.title("🚚 Supplier Segmentation")
st.sidebar.markdown("**K-Means Clustering Project**")
st.sidebar.markdown("*DataCo Smart Supply Chain*")
st.sidebar.markdown("---") # Horizontal line divider

page = st.sidebar.radio(
    "Navigate",
    ["📊 Overview", "🤖 Clustering Results", "💡 Business Insights"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Info**")
st.sidebar.info(
    f"📦 Total Orders : {len(df):,}\n\n"
    f"🗂️ Features      : {df.shape[1]}\n\n"
    f"🌍 Source        : Kaggle DataCo"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Tools Used**")
st.sidebar.markdown(
    "💻 Python · Scikit-learn\n\n"
    "📊 Pandas · Matplotlib\n\n"
    "🌐 Streamlit"
)

# PAGE 1 - Overview

if page == "📊 Overview":
    
    st.title("📊 Supply Chain Overview")
    st.markdown("Exploratory analysis of **180,519** real supply chain orders.")
    st.markdown("---")

    # --- Key metric cards ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Orders",       f"{len(df):,}")
    col2.metric("Late Delivery Risk", f"{df['Late_delivery_risk'].mean()*100:.1f}%")
    col3.metric("Avg Profit / Order", f"${df['Order Profit Per Order'].mean():.2f}")
    col4.metric("Avg Delay Gap",      f"{df['delay_gap'].mean():.2f} days")

    st.markdown("---")

    # --- Charts row 1 ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Delivery Status Distribution")
        st.image('outputs/chart1_delivery_status.png',
                 use_container_width=True)
    with col2:
        st.subheader("Late Delivery Risk by Shipping Mode")
        st.image('outputs/chart2_late_by_shipping_mode.png',
                 use_container_width=True)

    # --- Chart row 2 ---
    st.subheader("Actual vs Scheduled Shipping Days")
    st.image('outputs/chart3_shipping_days.png', use_container_width=True)

# PAGE 2 - Clustering Results

elif page == "🤖 Clustering Results":
    
    st.title("🤖 K-Means Clustering Results")
    st.markdown("Orders segmented into **3 groups** based on delivery performance.")
    st.markdown("---")

    # --- Cluster size cards ---
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "✅ Efficient Routes",
        f"{len(df_clean[df_clean['Cluster_Name']=='Efficient Routes']):,} orders"
    )
    col2.metric(
        "⚠️ Bottleneck Routes",
        f"{len(df_clean[df_clean['Cluster_Name']=='Bottleneck Routes']):,} orders"
    )
    col3.metric(
        "❌ Loss-Making Orders",
        f"{len(df_clean[df_clean['Cluster_Name']=='Loss-Making Orders']):,} orders"
    )

    st.markdown("---")

    # --- Elbow + Cluster sizes ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Elbow Method — Finding Optimal K")
        st.image('outputs/chart4_elbow_curve.png',
                 use_container_width=True)
    with col2:
        st.subheader("Number of Orders per Cluster")
        st.image('outputs/chart5_cluster_sizes.png',
                 use_container_width=True)

    # --- PCA ---
    st.subheader("PCA View — Clusters Visualised in 2D")
    st.image('outputs/chart6_pca_scatter.png', use_container_width=True)

    # --- Heatmap ---
    st.subheader("Cluster Feature Heatmap")
    st.image('outputs/chart7_heatmap.png', use_container_width=True)

# PAGE 3 - Business Insights

elif page == "💡 Business Insights":
    
    st.title("💡 Business Insights")
    st.markdown("What the clustering reveals about supply chain performance.")
    st.markdown("---")

    # --- Delay + Profit charts ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Average Delay Gap by Cluster")
        st.image('outputs/chart8_delay_gap.png',
                 use_container_width=True)
    with col2:
        st.subheader("Average Profit per Order by Cluster")
        st.image('outputs/chart9_profit.png',
                 use_container_width=True)

    st.markdown("---")

    # --- Insight cards ---
    st.subheader("Key Business Recommendations")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.success(
            "**✅ Efficient Routes**\n\n"
            "- 78,184 orders\n"
            "- Arrives **0.74 days early**\n"
            "- **$36** profit per order\n"
            "- Zero late delivery risk\n\n"
            "**Action:** Expand these routes and use as the company benchmark."
        )
    with col2:
        st.error(
            "**⚠️ Bottleneck Routes**\n\n"
            "- 95,712 orders\n"
            "- **1.63 days late** on average\n"
            "- 99% late delivery risk\n"
            "- Still profitable at $36\n\n"
            "**Action:** Investigate regions and renegotiate supplier contracts."
        )
    with col3:
        st.warning(
            "**❌ Loss-Making Orders**\n\n"
            "- 6,623 orders\n"
            "- **-$360 loss** per order\n"
            "- 57% late delivery risk\n"
            "- Highest order value ($284)\n\n"
            "**Action:** Urgent review — likely cancelled or returned orders."
        )

    st.markdown("---")

    # --- Interactive cluster explorer ---
    st.subheader("🔍 Explore a Cluster in Detail")

    selected = st.selectbox(
        "Select a cluster:",
        ['Efficient Routes', 'Bottleneck Routes', 'Loss-Making Orders']
    )

    cluster_data = df_clean[df_clean['Cluster_Name'] == selected]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Orders",
                f"{len(cluster_data):,}")
    col2.metric("Avg Delay Gap",
                f"{cluster_data['delay_gap'].mean():.2f} days")
    col3.metric("Avg Profit",
                f"${cluster_data['Order Profit Per Order'].mean():.2f}")
    col4.metric("Late Risk",
                f"{cluster_data['Late_delivery_risk'].mean()*100:.1f}%")

    st.markdown("**Statistical Summary for this cluster:**")
    st.dataframe(cluster_data.describe().round(2), use_container_width=True)

