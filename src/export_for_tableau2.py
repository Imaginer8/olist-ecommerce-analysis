import pandas as pd
from pathlib import Path

PROCESSED = Path(r'D:\workspace\trae\data_analysis2\data\processed')
OUTPUT = Path(r'D:\workspace\trae\data_analysis2\data\for_tableau')
OUTPUT.mkdir(exist_ok=True)

orders = pd.read_parquet(PROCESSED / 'orders_clean.parquet')
customers = pd.read_parquet(PROCESSED / 'customers_clean.parquet')
items = pd.read_parquet(PROCESSED / 'order_items_clean.parquet')
payments = pd.read_parquet(PROCESSED / 'order_payments_clean.parquet')
reviews = pd.read_parquet(PROCESSED / 'order_reviews_clean.parquet')
products = pd.read_parquet(PROCESSED / 'products_clean.parquet')
sellers = pd.read_parquet(PROCESSED / 'sellers_clean.parquet')
category = pd.read_parquet(PROCESSED / 'category_name_translation_clean.parquet')
rfm = pd.read_parquet(PROCESSED / 'rfm_segments.parquet')

df = orders.merge(customers, on='customer_id', how='left')

df = df.merge(items, on='order_id', how='left')

df = df.merge(payments.groupby('order_id', as_index=False).agg({
    'payment_type': lambda x: x.mode().iloc[0] if not x.mode().empty else 'unknown',
    'payment_installments': 'max',
    'payment_value': 'sum'
}), on='order_id', how='left')

df = df.merge(reviews.groupby('order_id', as_index=False).agg({
    'review_score': 'mean',
    'review_comment_message': lambda x: 'has_comment' if x.notna().any() else 'no_comment'
}), on='order_id', how='left')

df = df.merge(products[['product_id', 'product_category_name', 'product_weight_g', 
                        'product_length_cm', 'product_height_cm', 'product_width_cm']], 
              on='product_id', how='left')

df = df.merge(category, on='product_category_name', how='left')

df['product_category_name_english'] = df['product_category_name_english'].fillna(df['product_category_name'])

df['配送天数'] = (pd.to_datetime(df['order_delivered_customer_date']) - pd.to_datetime(df['order_purchase_timestamp'])).dt.days

df['准时状态'] = df.apply(lambda r: '准时' if pd.notna(r['order_delivered_customer_date']) and pd.notna(r['order_estimated_delivery_date']) and r['order_delivered_customer_date'] <= r['order_estimated_delivery_date'] else '延迟/其他', axis=1)

for col in df.select_dtypes('datetime64').columns:
    df[col] = df[col].astype(str)

df.to_csv(OUTPUT / 'dashboard_data.csv', index=False)
print(f'dashboard_data.csv saved ({len(df)} rows, {len(df.columns)} columns)')

products_cat = products.merge(category, on='product_category_name', how='left')
products_cat['product_category_name_english'] = products_cat['product_category_name_english'].fillna(products_cat['product_category_name'])
products_cat.to_csv(OUTPUT / 'products_with_category.csv', index=False)
print(f'products_with_category.csv saved ({len(products_cat)} rows)')

rfm.to_csv(OUTPUT / 'rfm_segments.csv', index=False)
print(f'rfm_segments.csv saved ({len(rfm)} rows)')

print('Done!')