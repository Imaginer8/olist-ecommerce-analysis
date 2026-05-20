import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import os

st.set_page_config(page_title='Olist E-Commerce Analysis', layout='wide')

BASE_DIR = Path(r'D:\workspace\trae\data_analysis2')
DATA_DIR = BASE_DIR / 'data' / 'processed'
OUTPUT_DIR = BASE_DIR / 'outputs'
ML_DIR = OUTPUT_DIR / 'ml'
RFM_DIR = OUTPUT_DIR / 'rfm'


@st.cache_data
def load_data():
    orders = pd.read_parquet(DATA_DIR / 'orders_clean.parquet')
    customers = pd.read_parquet(DATA_DIR / 'customers_clean.parquet')
    items = pd.read_parquet(DATA_DIR / 'order_items_clean.parquet')
    payments = pd.read_parquet(DATA_DIR / 'order_payments_clean.parquet')
    reviews = pd.read_parquet(DATA_DIR / 'order_reviews_clean.parquet')
    products = pd.read_parquet(DATA_DIR / 'products_clean.parquet')
    rfm = pd.read_parquet(DATA_DIR / 'rfm_segments.parquet')
    return orders, customers, items, payments, reviews, products, rfm


orders, customers, items, payments, reviews, products, rfm = load_data()

st.sidebar.title('Navigation')
page = st.sidebar.radio('Go to', [
    'Project Overview',
    'EDA Charts',
    'RFM Analysis',
    'ML Models',
    'Data Explorer',
])

if page == 'Project Overview':
    st.title('Olist Brazilian E-Commerce Analysis')
    st.markdown('---')

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric('Total Orders', f'{len(orders):,}')
    with col2:
        st.metric('Unique Customers', f'{customers["customer_unique_id"].nunique():,}')
    with col3:
        delivered = orders[orders['order_status'] == 'delivered']
        on_time = delivered['order_delivered_customer_date'] <= delivered['order_estimated_delivery_date']
        st.metric('On-Time Rate', f'{on_time.mean() * 100:.1f}%')
    with col4:
        total_rev = items['price'].sum()
        st.metric('Total Revenue', f'R${total_rev / 1e6:.2f}M')

    st.markdown('### Data Sources')
    st.markdown('''
    - **Dataset**: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
    - **Time Range**: 2016-09 to 2018-10
    - **Categories**: 71 product categories across 27 Brazilian states
    ''')

    st.markdown('### Project Structure')
    cols = st.columns(3)
    with cols[0]:
        st.markdown('**Data Pipeline**')
        st.markdown('''
        1. Data Preparation
        2. Data Cleaning
        3. EDA
        ''')
    with cols[1]:
        st.markdown('**Analysis**')
        st.markdown('''
        4. RFM Segmentation
        5. ML Modeling × 3
        ''')
    with cols[2]:
        st.markdown('**Delivery**')
        st.markdown('''
        6. Streamlit Dashboard
        ''')

elif page == 'EDA Charts':
    st.title('Exploratory Data Analysis')
    st.markdown('---')

    chart_files = {
        'Order Trends': 'eda_orders_trend.png',
        'Geography': 'eda_geography.png',
        'Products': 'eda_products.png',
        'Payments': 'eda_payments.png',
        'Reviews': 'eda_reviews.png',
        'Shipping': 'eda_shipping.png',
    }

    col1, col2 = st.columns(2)
    for i, (name, fname) in enumerate(chart_files.items()):
        img_path = OUTPUT_DIR / fname
        if img_path.exists():
            with (col1 if i % 2 == 0 else col2):
                st.subheader(name)
                st.image(str(img_path), use_container_width=True)

    st.markdown('### Key Insights')
    st.markdown('''
    - **Order volume** grew steadily from 2017 to 2018, peaking around mid-2018
    - **SP (São Paulo)** dominates both customer and seller locations
    - **Credit card** is the most popular payment method (74%)
    - **5-star reviews** account for 57.8% of all ratings
    - **Average delivery time** is ~12 days with 92.5% on-time rate
    - **Delivery time** is strongly correlated with review score
    ''')

elif page == 'RFM Analysis':
    st.title('RFM Customer Segmentation')
    st.markdown('---')

    col1, col2 = st.columns(2)
    with col1:
        img_path = RFM_DIR / 'rfm_analysis.png'
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)
    with col2:
        img_path = RFM_DIR / 'rfm_scatter.png'
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)

    st.markdown('### Segment Distribution')
    seg_counts = rfm['Segment'].value_counts()
    seg_df = pd.DataFrame({
        'Segment': seg_counts.index,
        'Count': seg_counts.values,
        'Percentage': (seg_counts.values / len(rfm) * 100).round(1),
    })
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    st.markdown('### Segment Characteristics')
    seg_stats = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().round(2)
    st.dataframe(seg_stats, use_container_width=True)

    st.markdown('### Business Recommendations')
    st.markdown('''
    - **Champions (1.7%)**: VIP program, exclusive offers to retain
    - **Loyal Customers**: Reward loyalty, cross-sell related products
    - **New Customers (48.5%)**: Nurture with onboarding, encourage 2nd purchase
    - **At Risk (0.6%)**: Re-engagement campaigns, special discounts
    - **Lost**: Win-back campaigns or focus retention on higher-value segments
    ''')

elif page == 'ML Models':
    st.title('Machine Learning Models')
    st.markdown('---')

    tab1, tab2, tab3 = st.tabs([
        'Delivery Prediction',
        'LTV Prediction',
        'Review Score Prediction',
    ])

    with tab1:
        st.subheader('Delivery On-Time Classification')
        img_path = ML_DIR / 'task1_delivery_prediction.png'
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)

        res1_path = ML_DIR / 'task1_results.csv'
        if res1_path.exists():
            res1 = pd.read_csv(res1_path)
            st.dataframe(res1, use_container_width=True, hide_index=True)

        st.markdown('''
        **Best Model**: Random Forest (ROC-AUC: 0.726)
        - High precision (94.6%) - when predicting on-time, it's very reliable
        - Balanced recall - catches most on-time deliveries
        - Key features: on_time rate, delivery time, same_state indicator
        ''')

    with tab2:
        st.subheader('Customer LTV Regression')
        img_path = ML_DIR / 'task2_ltv_prediction.png'
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)

        res2_path = ML_DIR / 'task2_results.csv'
        if res2_path.exists():
            res2 = pd.read_csv(res2_path)
            st.dataframe(res2, use_container_width=True, hide_index=True)

        st.markdown('''
        **Best Model**: Random Forest (R²: 0.32)
        - Most important features: freight cost, installment count, customer state
        - LTV prediction is challenging due to high variance in spending
        - MAE of R$64 means predictions are off by ~45% on average
        ''')

    with tab3:
        st.subheader('Review Score Multi-Class Classification')
        img_path = ML_DIR / 'task3_score_prediction.png'
        if img_path.exists():
            st.image(str(img_path), use_container_width=True)

        res3_path = ML_DIR / 'task3_results.csv'
        if res3_path.exists():
            res3 = pd.read_csv(res3_path)
            st.dataframe(res3, use_container_width=True, hide_index=True)

        st.markdown('''
        **Best Model**: Random Forest (F1-weighted: 0.478)
        - **Delivery time** and **on-time status** are the strongest predictors
        - Model struggles to distinguish between adjacent scores (3 vs 4)
        - 5-star reviews are easiest to predict due to class imbalance
        ''')

elif page == 'Data Explorer':
    st.title('Data Explorer')
    st.markdown('---')

    dataset = st.selectbox('Select Dataset', [
        'orders', 'customers', 'order_items', 'order_payments',
        'order_reviews', 'products', 'rfm_segments',
    ])

    data_map = {
        'orders': orders,
        'customers': customers,
        'order_items': items,
        'order_payments': payments,
        'order_reviews': reviews,
        'products': products,
        'rfm_segments': rfm,
    }

    df = data_map[dataset]
    st.write(f'**Rows**: {len(df):,} | **Columns**: {len(df.columns)}')

    st.dataframe(df.head(100), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.write('**Column Info**')
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Dtype': df.dtypes.values,
            'Null': df.isnull().sum().values,
            'Null%': (df.isnull().sum().values / len(df) * 100).round(1),
        })
        st.dataframe(col_info, use_container_width=True, hide_index=True)

    with col2:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            st.write('**Numeric Summary**')
            st.dataframe(df[numeric_cols].describe().round(2), use_container_width=True)

st.sidebar.markdown('---')
st.sidebar.markdown('**Data Source**: [Olist Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)')
st.sidebar.markdown(f'**Last Updated**: 2026-05-20')