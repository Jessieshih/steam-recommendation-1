import streamlit as st
import pandas as pd
import numpy as np
import gower
from scipy.cluster.hierarchy import linkage, fcluster
from mlxtend.frequent_patterns import apriori, association_rules

# --- 0. 網頁基本設定 ---
st.set_page_config(page_title="Steam 推薦決策系統", layout="wide")

# --- 1. 分群運算 (使用快取，避免重複計算) ---
@st.cache_data
def run_clustering_and_preprocess():
    # 讀取資料
    df = pd.read_excel('steam_games_1000_change.xlsx')
    
    # 選取分群特徵
    personal_cols = ['性別', '年齡', '主要玩法', '每週遊玩時數', '遊戲動機', '每月預算', '嘗試新遊戲程度', '購買時看重因素']
    df_sub = df[personal_cols].copy()
    
    # 填補缺失值
    for col in df_sub.columns:
        fill_val = df_sub[col].mode()[0] if df_sub[col].dtype == 'object' else df_sub[col].median()
        df_sub[col] = df_sub[col].fillna(fill_val)
    
    # Gower 分群核心程式
    dist_matrix = gower.gower_matrix(df_sub)
    Z = linkage(dist_matrix, method='complete')
    
    # 正式貼上標籤 (k=4)
    df['Cluster'] = fcluster(Z, 4, criterion='maxclust')
    df['Cluster'] = df['Cluster'].apply(lambda x: f'Cluster {x}')
    
    # 準備關聯分析矩陣 (將類別欄位轉為 One-hot)
    # 包含 Cluster, 年齡, 玩法, 動機, 以及所有遊戲
    game_dummies = df['所有遊戲'].str.get_dummies(sep=',')
    game_dummies.columns = [c.split('(')[0].strip() for c in game_dummies.columns]
    
    # 把個人特徵也轉成可分析的 One-hot (監督式邏輯)
    feature_dummies = pd.get_dummies(df[['Cluster', '年齡', '主要玩法', '遊戲動機', '遊戲偏好']])
    
    # 合併為最終布林矩陣
    basket = pd.concat([feature_dummies, game_dummies], axis=1).astype(bool)
    
    return df, basket, personal_cols

# 執行一次性分群
df, basket, personal_cols = run_clustering_and_preprocess()

# --- 2. 側邊欄：滑動參數設定 ---
st.sidebar.header("⚙️ 關聯分析參數設定")
min_sup = st.sidebar.slider("最小支持度 (Support)", 0.01, 0.20, 0.05, step=0.01)
min_conf = st.sidebar.slider("最小信賴度 (Confidence)", 0.1, 1.0, 0.3, step=0.05)
min_lift = st.sidebar.slider("最小增益度 (Lift)", 1.0, 5.0, 1.2, step=0.1)

# --- 3. 主畫面：特徵與遊戲選擇 (你的需求 2) ---
st.title("🎮 Steam 玩家群體與遊戲推薦系統")

st.subheader("🔍 步驟 1：設定玩家特徵與已知條件")
col1, col2 = st.columns(2)

with col1:
    # (需求 1) 群組選擇
    sel_cluster = st.selectbox("選擇核心群組 (Cluster):", ["(不限)"] + sorted(df['Cluster'].unique()))
    # (需求 2) 其他特徵
    sel_age = st.multiselect("年齡區間:", options=sorted(df['年齡'].unique()))
    sel_playstyle = st.multiselect("主要玩法:", options=df['主要玩法'].unique())

with col2:
    sel_motive = st.multiselect("遊戲動機:", options=df['遊戲動機'].unique())
    # 過濾出遊戲名稱的欄位 (排除 Cluster, 年齡等特徵欄位)
    game_list = [c for c in basket.columns if "Cluster" not in c and "年齡" not in c and "玩法" not in c and "動機" not in c]
    sel_games = st.multiselect("已在遊玩的遊戲:", options=game_list)

# --- 4. 推薦計算與顯示 ---
if st.button("🚀 生成推薦名單"):
    # 構建使用者的搜尋特徵集合
    user_criteria = []
    if sel_cluster != "(不限)": user_criteria.append(f"Cluster_{sel_cluster}")
    user_criteria.extend([f"年齡_{a}" for a in sel_age])
    user_criteria.extend([f"主要玩法_{p}" for p in sel_playstyle])
    user_criteria.extend([f"遊戲動機_{m}" for m in sel_motive])
    user_criteria.extend(sel_games)
    
    if not user_criteria:
        st.warning("請至少選擇一個條件進行推薦！")
    else:
        # 計算 Apriori
        frequent_itemsets = apriori(basket, min_support=min_sup, use_colnames=True)
        
        if frequent_itemsets.empty:
            st.error("找不到符合支持度的組合，請嘗試調低滑桿數值。")
        else:
            rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
            rules = rules[rules['confidence'] >= min_conf]
            
            # 過濾：前項(Antecedents)必須包含使用者選的特徵
            # 後項(Consequents)必須是遊戲 (不包含特徵標籤)
            final_rules = rules[
                rules['antecedents'].apply(lambda x: any(item in x for item in user_criteria)) &
                rules['consequents'].apply(lambda x: not any(tag in str(x) for tag in ["Cluster", "年齡", "玩法"]))
            ]
            
            if final_rules.empty:
                st.info("目前的條件與門檻下沒有產生推薦規則。")
            else:
                st.success(f"找到 {len(final_rules)} 條推薦規則：")
                # 美化結果表格
                final_rules['條件'] = final_rules['antecedents'].apply(lambda x: list(x))
                final_rules['推薦給他'] = final_rules['consequents'].apply(lambda x: list(x))
                st.dataframe(final_rules[['條件', '推薦給他', 'support', 'confidence', 'lift']].sort_values('lift', ascending=False))