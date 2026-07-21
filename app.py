import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Intelligent Customer Segmentation & Marketing Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DIRECTORY & MODEL PATHS ---
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "customer_segmentation_model.pkl")
DATA_PATH = os.path.join(APP_DIR, "customer_data.csv")

# --- CUSTOM CSS FOR HIGH-END UI ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 2.2rem;
        border-radius: 16px;
        color: #ffffff;
        box-shadow: 0 10px 25px rgba(0,0,0,0.3);
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-header h1 {
        font-weight: 700;
        font-size: 2.2rem;
        color: #ffffff;
        margin-bottom: 0.5rem;
    }
    
    .main-header p {
        color: #b0bec5;
        font-size: 1.05rem;
        margin-bottom: 0;
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.2);
    }
    
    .metric-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #90a4ae;
        font-weight: 600;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00e676;
        margin-top: 0.3rem;
    }
    
    .persona-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.95rem;
        color: white;
        margin-bottom: 1rem;
    }
    
    .strategy-box {
        background: rgba(15, 23, 42, 0.8);
        border-left: 5px solid #3b82f6;
        padding: 1.2rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        border-radius: 8px;
        font-weight: 600;
        padding: 10px 16px;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL & DATA ---
@st.cache_resource
def load_model_payload():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

model_payload = load_model_payload()
df = load_dataset()

# --- HEADER SECTION ---
st.markdown("""
<div class="main-header">
    <h1>🧠 Intelligent Customer Segmentation & Personalization Engine</h1>
    <p>Leveraging unsupervised Machine Learning (K-Means + PCA) & RFM modeling for targeted precision marketing campaigns.</p>
</div>
""", unsafe_allow_html=True)

if model_payload is None or df is None:
    st.error("⚠️ Model payload or dataset not found. Please execute `generate_model.py` first.")
    st.stop()

scaler = model_payload['scaler']
kmeans = model_payload['kmeans']
pca = model_payload['pca']
feature_cols = model_payload['feature_cols']
persona_mapping = model_payload['persona_mapping']
marketing_strategies = model_payload['marketing_strategies']

# --- SIDEBAR CONTROL PANEL ---
st.sidebar.image("https://img.icons8.com/isometric-line/100/3b82f6/brain.png", width=70)
st.sidebar.title("⚙️ Engine Controls")
st.sidebar.markdown("---")

st.sidebar.success("🟢 ML Pipeline Active: K-Means (K=4)")
st.sidebar.info(f"📊 Total Records: **{len(df):,}** customers")

st.sidebar.markdown("### 📌 Segment Filter")
selected_persona_filter = st.sidebar.selectbox(
    "Filter Analytics by Persona:",
    ["All Segments"] + list(marketing_strategies.keys())
)

st.sidebar.markdown("---")
st.sidebar.caption("🚀 Antigravity Agentic Platform | Powered by Scikit-Learn & Streamlit")

# --- TOP LEVEL METRIC CARDS ---
filtered_df = df if selected_persona_filter == "All Segments" else df[df['Persona'] == selected_persona_filter]

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Selected Customers</div>
        <div class="metric-value">{len(filtered_df):,}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    total_rev = filtered_df['Monetary'].sum()
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Total Segment Spend</div>
        <div class="metric-value">${total_rev:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    avg_rec = filtered_df['Recency'].mean()
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Avg Recency (Days)</div>
        <div class="metric-value" style="color: #64b5f6;">{avg_rec:.1f}</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    avg_freq = filtered_df['Frequency'].mean()
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Avg Order Frequency</div>
        <div class="metric-value" style="color: #ffb74d;">{avg_freq:.1f}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# --- MAIN TABS LAYOUT ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Executive Analytics & PCA Space",
    "🎯 Individual Customer Predictor",
    "📁 Batch Segmenter & Export",
    "📘 Google Colab & Technical Setup"
])

# ==========================================
# TAB 1: EXECUTIVE ANALYTICS & PCA SPACE
# ==========================================
with tab1:
    st.subheader("🌐 3D Interactive Customer Segmentation Space")
    st.markdown("Each point represents a customer mapped into reduced Principal Component Analysis (PCA) dimensions.")
    
    col_plot, col_info = st.columns([7, 3])
    
    with col_plot:
        fig_3d = px.scatter_3d(
            filtered_df,
            x='PCA_1', y='PCA_2', z='PCA_3',
            color='Persona',
            color_discrete_map={
                "VIP Champions": "#9b59b6",
                "Loyal Steady Buyers": "#3498db",
                "At-Risk High-Spenders": "#e74c3c",
                "New / Bargain Seekers": "#2ecc71"
            },
            hover_data=['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Annual_Income'],
            opacity=0.85,
            height=550
        )
        fig_3d.update_layout(
            template="plotly_dark",
            margin=dict(l=0, r=0, b=0, t=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_3d, use_container_width=True)
    
    with col_info:
        st.markdown("### 🏆 Segment Distribution")
        persona_counts = df['Persona'].value_counts().reset_index()
        persona_counts.columns = ['Persona', 'Count']
        
        fig_pie = px.pie(
            persona_counts,
            values='Count',
            names='Persona',
            hole=0.4,
            color='Persona',
            color_discrete_map={
                "VIP Champions": "#9b59b6",
                "Loyal Steady Buyers": "#3498db",
                "At-Risk High-Spenders": "#e74c3c",
                "New / Bargain Seekers": "#2ecc71"
            }
        )
        fig_pie.update_layout(
            template="plotly_dark",
            showlegend=False,
            height=300,
            margin=dict(l=10, r=10, b=10, t=10)
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.markdown("**Key Takeaway:** VIPs and Loyal Buyers represent over **50% of revenue**, while At-Risk customers require immediate automated re-engagement.")

    st.markdown("---")
    st.subheader("🕸️ Multi-Dimensional Radar Comparison Across Personas")
    
    # Calculate scaled radar means
    radar_data = df.groupby('Persona')[['Recency', 'Frequency', 'Monetary', 'Age', 'Annual_Income', 'Web_Visits_Per_Month']].mean()
    # Normalize for radar visualization (0 to 1 scale)
    radar_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())
    
    categories = list(radar_norm.columns)
    
    fig_radar = go.Figure()
    colors_map = {
        "VIP Champions": "#9b59b6",
        "Loyal Steady Buyers": "#3498db",
        "At-Risk High-Spenders": "#e74c3c",
        "New / Bargain Seekers": "#2ecc71"
    }
    
    for persona_name in radar_norm.index:
        fig_radar.add_trace(go.Scatterpolar(
            r=radar_norm.loc[persona_name].values.tolist() + [radar_norm.loc[persona_name].values[0]],
            theta=categories + [categories[0]],
            fill='toself',
            name=persona_name,
            line_color=colors_map.get(persona_name, "#ffffff"),
            opacity=0.6
        ))
        
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template="plotly_dark",
        height=450,
        margin=dict(l=40, r=40, b=40, t=40)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# ==========================================
# TAB 2: INDIVIDUAL CUSTOMER PREDICTOR
# ==========================================
with tab2:
    st.subheader("🎯 Real-Time Customer Persona Classification & Marketing Generator")
    st.markdown("Adjust customer attributes below to predict their segment and generate targeted marketing recommendations.")
    
    col_input, col_result = st.columns([5, 7])
    
    with col_input:
        st.markdown("#### 📥 Customer Input Profile")
        
        recency = st.slider("Recency (Days since last purchase):", 1, 365, 12, help="Lower recency indicates recent activity.")
        frequency = st.slider("Frequency (Total Number of Orders):", 1, 80, 32, help="Total transactions completed.")
        monetary = st.number_input("Monetary Value ($ Total Lifetime Spend):", min_value=10.0, max_value=20000.0, value=4800.0, step=100.0)
        
        st.markdown("---")
        age = st.slider("Customer Age:", 18, 80, 38)
        income = st.slider("Annual Income ($ in thousands):", 15.0, 250.0, 115.0, step=5.0)
        web_visits = st.slider("Web Visits per Month:", 1, 40, 18)
        
        predict_btn = st.button("🚀 Classify Segment & Draft Campaign", use_container_width=True, type="primary")

    with col_result:
        # Perform inference
        input_data = pd.DataFrame([{
            'Recency': recency,
            'Frequency': frequency,
            'Monetary': monetary,
            'Age': age,
            'Annual_Income': income,
            'Web_Visits_Per_Month': web_visits
        }])
        
        input_log = input_data.copy()
        input_log['Recency'] = np.log1p(input_data['Recency'])
        input_log['Frequency'] = np.log1p(input_data['Frequency'])
        input_log['Monetary'] = np.log1p(input_data['Monetary'])
        
        input_scaled = scaler.transform(input_log)
        predicted_cluster = kmeans.predict(input_scaled)[0]
        predicted_persona = persona_mapping[predicted_cluster]
        
        strat = marketing_strategies[predicted_persona]
        
        st.markdown("#### 🏷️ Classification Results")
        
        st.markdown(f"""
        <div style="background-color: {strat['color']}22; border: 2px solid {strat['color']}; padding: 1.2rem; border-radius: 12px;">
            <h2 style="color: {strat['color']}; margin:0;">{strat['title']}</h2>
            <p style="color: #e2e8f0; font-size: 1rem; margin-top: 0.5rem;">{strat['description']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📢 Tailored Marketing Strategy")
        
        st.markdown(f"**⚡ Recommended Action:** {strat['action']}")
        st.markdown(f"**🎯 Strategic Priority:** `{strat['priority']}`")
        st.markdown(f"**🎁 Incentive / Offer:** `{strat['discount_offer']}`")
        
        st.markdown("**📡 Optimal Communication Channels:**")
        st.write(" • " + "\n • ".join(strat['channels']))
        
        st.markdown("---")
        st.markdown("### ✉️ Generated Personalised Campaign Copy")
        st.info(f"\"{strat['sample_copy']}\"")
        
        st.button("📋 Copy Email Template to Clipboard", key="copy_btn")

# ==========================================
# TAB 3: BATCH SEGMENTER & EXPORT
# ==========================================
with tab3:
    st.subheader("📁 Batch Dataset Processing & Export")
    st.markdown("View all segmented customer records, filter by assigned segment, and export the enriched dataset.")
    
    col_f1, col_f2 = st.columns([4, 4])
    with col_f1:
        search_query = st.text_input("🔍 Search Customer ID:", "")
    with col_f2:
        persona_select = st.multiselect(
            "Filter by Personas:",
            options=list(marketing_strategies.keys()),
            default=list(marketing_strategies.keys())
        )
        
    batch_df = df[df['Persona'].isin(persona_select)]
    if search_query:
        batch_df = batch_df[batch_df['CustomerID'].str.contains(search_query, case=False)]
        
    st.dataframe(
        batch_df[['CustomerID', 'Persona', 'Recency', 'Frequency', 'Monetary', 'Age', 'Annual_Income', 'Web_Visits_Per_Month']],
        use_container_width=True,
        height=400
    )
    
    csv_data = batch_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Enriched Segmented Dataset (CSV)",
        data=csv_data,
        file_name="segmented_customers_export.csv",
        mime="text/csv",
        type="primary"
    )

# ==========================================
# TAB 4: GOOGLE COLAB & TECHNICAL SETUP
# ==========================================
with tab4:
    st.subheader("📘 Google Colab Notebook & ML Architecture")
    st.markdown(r"""
    This project includes a complete, fully documented **Google Colab Notebook** (`Intelligent_Customer_Segmentation.ipynb`).
    
    ### 🔬 Machine Learning Pipeline Architecture:
    1. **Data Preprocessing & Skew Correction**:
       - RFM distributions are heavily right-skewed in retail e-commerce.
       - Log transformation formula applied: $x_{log} = \ln(1 + x)$
    2. **Z-Score Feature Standardization**:
       - Ensures all inputs share zero mean ($\mu = 0$) and unit variance ($\sigma = 1$).
       - Formula: $z = \frac{x - \mu}{\sigma}$
    3. **K-Means Unsupervised Clustering**:
       - Partitioning algorithm optimizing Within-Cluster Sum of Squares (WCSS):
       $$ \arg\min_{S} \sum_{i=1}^{k} \sum_{x \in S_i} \| x - \mu_i \|^2 $$
    4. **PCA Dimensionality Reduction**:
       - Projects 6-dimensional scaled features onto 3 orthogonal principal directions for visualization.
    
    ---
    
    ### ☁️ How to run in Google Colab:
    1. Download or open `Intelligent_Customer_Segmentation.ipynb` from the project directory.
    2. Upload the file to [Google Colab](https://colab.research.google.com/).
    3. Run all cells (`Ctrl + F9` / `Cmd + F9`).
    4. The notebook will automatically perform EDA, plot the Elbow curve & Silhouette scores, fit the models, and export `customer_segmentation_model.pkl`.
    """)
