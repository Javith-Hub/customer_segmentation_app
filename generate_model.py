import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

PROJECT_DIR = r"C:\Users\javit\.gemini\antigravity\scratch\customer_segmentation_app"
os.makedirs(PROJECT_DIR, exist_ok=True)

def generate_synthetic_data(n_samples=1200, seed=42):
    np.random.seed(seed)
    n_per_cluster = n_samples // 4
    
    # 1. VIP Champions (Low Recency, High Frequency, High Spend)
    vip_recency = np.random.randint(1, 30, n_per_cluster)
    vip_frequency = np.random.randint(25, 60, n_per_cluster)
    vip_monetary = np.random.uniform(2500, 8000, n_per_cluster)
    vip_age = np.random.randint(30, 58, n_per_cluster)
    vip_income = np.random.uniform(85, 180, n_per_cluster)
    vip_web = np.random.randint(10, 30, n_per_cluster)
    
    # 2. Loyal Steady Buyers (Medium Recency, Medium-High Frequency, Moderate Spend)
    loyal_recency = np.random.randint(15, 60, n_per_cluster)
    loyal_frequency = np.random.randint(12, 30, n_per_cluster)
    loyal_monetary = np.random.uniform(900, 2600, n_per_cluster)
    loyal_age = np.random.randint(22, 65, n_per_cluster)
    loyal_income = np.random.uniform(50, 105, n_per_cluster)
    loyal_web = np.random.randint(8, 20, n_per_cluster)
    
    # 3. At-Risk High Spenders (High Recency - inactive, High Past Spend)
    risk_recency = np.random.randint(90, 250, n_per_cluster)
    risk_frequency = np.random.randint(15, 45, n_per_cluster)
    risk_monetary = np.random.uniform(1800, 6000, n_per_cluster)
    risk_age = np.random.randint(35, 68, n_per_cluster)
    risk_income = np.random.uniform(70, 150, n_per_cluster)
    risk_web = np.random.randint(1, 8, n_per_cluster)
    
    # 4. Bargain / New Shoppers (Recent, Low Frequency, Low Spend)
    bargain_recency = np.random.randint(5, 45, n_per_cluster)
    bargain_frequency = np.random.randint(1, 8, n_per_cluster)
    bargain_monetary = np.random.uniform(50, 450, n_per_cluster)
    bargain_age = np.random.randint(18, 40, n_per_cluster)
    bargain_income = np.random.uniform(25, 65, n_per_cluster)
    bargain_web = np.random.randint(5, 25, n_per_cluster)
    
    # Combine datasets
    recency = np.concatenate([vip_recency, loyal_recency, risk_recency, bargain_recency])
    frequency = np.concatenate([vip_frequency, loyal_frequency, risk_frequency, bargain_frequency])
    monetary = np.concatenate([vip_monetary, loyal_monetary, risk_monetary, bargain_monetary])
    age = np.concatenate([vip_age, loyal_age, risk_age, bargain_age])
    income = np.concatenate([vip_income, loyal_income, risk_income, bargain_income])
    web_visits = np.concatenate([vip_web, loyal_web, risk_web, bargain_web])
    
    customer_ids = [f"CUST-{1001 + i}" for i in range(n_samples)]
    
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Recency': recency,
        'Frequency': frequency,
        'Monetary': np.round(monetary, 2),
        'Age': age,
        'Annual_Income': np.round(income, 1),
        'Web_Visits_Per_Month': web_visits
    })
    
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df

def train_and_export():
    df = generate_synthetic_data(n_samples=1200)
    
    feature_cols = ['Recency', 'Frequency', 'Monetary', 'Age', 'Annual_Income', 'Web_Visits_Per_Month']
    X = df[feature_cols].copy()
    
    # Apply log transformation to skewed RFM columns
    X_transformed = X.copy()
    X_transformed['Recency'] = np.log1p(X['Recency'])
    X_transformed['Frequency'] = np.log1p(X['Frequency'])
    X_transformed['Monetary'] = np.log1p(X['Monetary'])
    
    # Standard Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_transformed)
    
    # Train K-Means with 4 clusters
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X_scaled)
    df['Cluster'] = cluster_labels
    
    # Train PCA for 3D visualization
    pca = PCA(n_components=3, random_state=42)
    pca_features = pca.fit_transform(X_scaled)
    df['PCA_1'] = pca_features[:, 0]
    df['PCA_2'] = pca_features[:, 1]
    df['PCA_3'] = pca_features[:, 2]
    
    # Characterize clusters to map to human-friendly personas
    cluster_stats = df.groupby('Cluster')[['Recency', 'Frequency', 'Monetary', 'Annual_Income']].mean()
    
    persona_mapping = {}
    for cluster_id in range(4):
        c_stats = cluster_stats.loc[cluster_id]
        rec = c_stats['Recency']
        freq = c_stats['Frequency']
        mon = c_stats['Monetary']
        
        if mon > 3000 and rec < 50:
            name = "VIP Champions"
        elif rec > 80:
            name = "At-Risk High-Spenders"
        elif mon < 600:
            name = "New / Bargain Seekers"
        else:
            name = "Loyal Steady Buyers"
        persona_mapping[cluster_id] = name

    df['Persona'] = df['Cluster'].map(persona_mapping)
    
    marketing_strategies = {
        "VIP Champions": {
            "title": "💎 VIP Champions",
            "description": "Top tier high-value customers with frequent purchases and high monetary contribution.",
            "action": "Exclusive Concierge & VIP Perks",
            "channels": ["Direct VIP SMS", "Personal Account Manager", "Private Email Club"],
            "discount_offer": "Free Express Shipping + Double Loyalty Points (No heavy discounts needed)",
            "sample_copy": "Exclusive VIP Preview: Experience our private luxury collection 48 hours before public release.",
            "color": "#9b59b6",
            "priority": "High Retention & Upsell"
        },
        "Loyal Steady Buyers": {
            "title": "🎯 Loyal Steady Buyers",
            "description": "Consistent customers with moderate-to-high frequency and stable purchase power.",
            "action": "Cross-Selling & Subscription Upgrades",
            "channels": ["Targeted Email Newsletters", "Mobile App Notifications"],
            "discount_offer": "15% Off Next Purchase with Bundle",
            "sample_copy": "Handpicked for you: Based on your order history, save 15% when you try our top-rated pairing!",
            "color": "#3498db",
            "priority": "Engagement & Basket Size Growth"
        },
        "At-Risk High-Spenders": {
            "title": "⚠️ At-Risk High-Spenders",
            "description": "High lifetime value customers who haven't made a purchase in a long time (lapsing).",
            "action": "Urgent Win-Back Campaign & Feedback Survey",
            "channels": ["Re-engagement Email", "Retargeting Ads", "Direct Mail Coupon"],
            "discount_offer": "$50 Instant Credit on orders over $150 (Limited 7 Days)",
            "sample_copy": "We miss you! Here is an exclusive $50 gift card to welcome you back. Valid this week only.",
            "color": "#e74c3c",
            "priority": "Urgent Re-activation"
        },
        "New / Bargain Seekers": {
            "title": "🌱 New / Bargain Seekers",
            "description": "Recent shoppers with low transaction history, price-sensitive or testing the platform.",
            "action": "Welcome Onboarding & First-Purchase Incentive",
            "channels": ["Welcome Email Series", "Social Media Retargeting", "In-App Banners"],
            "discount_offer": "20% Off First/Second Order",
            "sample_copy": "Welcome to our family! Take 20% off your checkout today and explore our bestsellers.",
            "color": "#2ecc71",
            "priority": "Conversion & Habits Building"
        }
    }
    
    csv_path = os.path.join(PROJECT_DIR, "customer_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV dataset to: {csv_path}")
    
    model_payload = {
        'scaler': scaler,
        'kmeans': kmeans,
        'pca': pca,
        'feature_cols': feature_cols,
        'persona_mapping': persona_mapping,
        'marketing_strategies': marketing_strategies
    }
    
    model_path = os.path.join(PROJECT_DIR, "customer_segmentation_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model_payload, f)
    print(f"Saved trained model payload to: {model_path}")

if __name__ == '__main__':
    train_and_export()
