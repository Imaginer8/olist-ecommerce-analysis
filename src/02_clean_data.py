import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(r'D:\workspace\trae\data_analysis2\data\raw')
OUTPUT_DIR = Path(r'D:\workspace\trae\data_analysis2\data\processed')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATE_COLS_ORDERS = [
    'order_purchase_timestamp', 'order_approved_at',
    'order_delivered_carrier_date', 'order_delivered_customer_date',
    'order_estimated_delivery_date'
]

DATE_COLS_REVIEWS = ['review_creation_date', 'review_answer_timestamp']

ZIP_COLS = {
    'customers': ['customer_zip_code_prefix'],
    'sellers': ['seller_zip_code_prefix'],
    'geolocation': ['geolocation_zip_code_prefix'],
}

CITY_COLS = {
    'customers': ['customer_city'],
    'sellers': ['seller_city'],
    'geolocation': ['geolocation_city'],
}

NUMERIC_COLS = {
    'products': ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm', 'product_name_lenght', 'product_description_lenght', 'product_photos_qty'],
    'order_items': ['price', 'freight_value'],
    'order_payments': ['payment_value'],
}


def load_data() -> dict[str, pd.DataFrame]:
    files = {
        'customers': 'olist_customers_dataset.csv',
        'geolocation': 'olist_geolocation_dataset.csv',
        'order_items': 'olist_order_items_dataset.csv',
        'order_payments': 'olist_order_payments_dataset.csv',
        'order_reviews': 'olist_order_reviews_dataset.csv',
        'orders': 'olist_orders_dataset.csv',
        'products': 'olist_products_dataset.csv',
        'sellers': 'olist_sellers_dataset.csv',
        'category_name_translation': 'product_category_name_translation.csv',
    }
    return {name: pd.read_csv(RAW_DIR / fname) for name, fname in files.items()}


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[orders] 原始行数: {len(df)}')
    for col in DATE_COLS_ORDERS:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    for col in DATE_COLS_ORDERS:
        na_count = df[col].isna().sum()
        if na_count > 0:
            print(f'[orders] 列 {col} 缺失值: {na_count} ({na_count/len(df)*100:.1f}%)')
    df = df.sort_values('order_purchase_timestamp').reset_index(drop=True)
    print(f'[orders] 清洗完成, 行数: {len(df)}')
    return df


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[customers] 原始行数: {len(df)}')
    for col in ZIP_COLS['customers']:
        df[col] = df[col].astype(str).str.zfill(5)
    for col in CITY_COLS['customers']:
        df[col] = df[col].str.strip().str.title()
    dup_count = df['customer_unique_id'].duplicated(keep=False).sum()
    if dup_count > 0:
        print(f'[customers] 重复 customer_unique_id 数: {dup_count}')
    print(f'[customers] 清洗完成, 行数: {len(df)}')
    return df


def clean_order_items(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[order_items] 原始行数: {len(df)}')
    df['shipping_limit_date'] = pd.to_datetime(df['shipping_limit_date'], errors='coerce')
    for col in NUMERIC_COLS['order_items']:
        anomalies = df[df[col] <= 0]
        if len(anomalies) > 0:
            print(f'[order_items] 列 {col} 异常值(≤0): {len(anomalies)} 行')
    print(f'[order_items] 清洗完成, 行数: {len(df)}')
    return df


def clean_order_payments(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[order_payments] 原始行数: {len(df)}')
    anomalies = df[df['payment_value'] <= 0]
    if len(anomalies) > 0:
        print(f'[order_payments] payment_value ≤0: {len(anomalies)} 行')
    print(f'[order_payments] payment_type 唯一值: {df["payment_type"].unique()}')
    print(f'[order_payments] 清洗完成, 行数: {len(df)}')
    return df


def clean_order_reviews(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[order_reviews] 原始行数: {len(df)}')
    for col in DATE_COLS_REVIEWS:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    for col in ['review_comment_title', 'review_comment_message']:
        na_rate = df[col].isna().mean() * 100
        print(f'[order_reviews] 列 {col} 缺失率: {na_rate:.1f}%')
    print(f'[order_reviews] review_score 分布:')
    print(df['review_score'].value_counts().sort_index().to_dict())
    print(f'[order_reviews] 清洗完成, 行数: {len(df)}')
    return df


def clean_products(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[products] 原始行数: {len(df)}')
    na_cat = df['product_category_name'].isna().sum()
    if na_cat > 0:
        print(f'[products] product_category_name 缺失: {na_cat} ({na_cat/len(df)*100:.1f}%)')
        df['product_category_name'] = df['product_category_name'].fillna('unknown')
    for col in NUMERIC_COLS['products']:
        bad = df[(df[col] <= 0) & df[col].notna()]
        if len(bad) > 0:
            print(f'[products] 列 {col} 异常值(≤0): {len(bad)} 行')
    print(f'[products] 清洗完成, 行数: {len(df)}')
    return df


def clean_sellers(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[sellers] 原始行数: {len(df)}')
    for col in ZIP_COLS['sellers']:
        df[col] = df[col].astype(str).str.zfill(5)
    for col in CITY_COLS['sellers']:
        df[col] = df[col].str.strip().str.title()
    print(f'[sellers] 清洗完成, 行数: {len(df)}')
    return df


def clean_geolocation(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[geolocation] 原始行数: {len(df)}')
    for col in ZIP_COLS['geolocation']:
        df[col] = df[col].astype(str).str.zfill(5)
    for col in CITY_COLS['geolocation']:
        df[col] = df[col].str.strip().str.title()
    before = len(df)
    df = df.groupby('geolocation_zip_code_prefix', as_index=False).agg({
        'geolocation_lat': 'mean',
        'geolocation_lng': 'mean',
        'geolocation_city': 'first',
        'geolocation_state': 'first',
    })
    print(f'[geolocation] 去重后行数: {len(df)} (去重 {before - len(df)} 行)')
    print(f'[geolocation] 清洗完成, 行数: {len(df)}')
    return df


def clean_category_translation(df: pd.DataFrame) -> pd.DataFrame:
    print(f'\n[category_name_translation] 原始行数: {len(df)}')
    un_translated = df[df['product_category_name'].isna() | df['product_category_name_english'].isna()]
    if len(un_translated) > 0:
        print(f'[category_name_translation] 未翻译的行: {len(un_translated)}')
    print(f'[category_name_translation] 清洗完成, 行数: {len(df)}')
    return df


def main():
    dfs = load_data()

    CLEAN_FUNCTIONS = {
        'orders': clean_orders,
        'customers': clean_customers,
        'order_items': clean_order_items,
        'order_payments': clean_order_payments,
        'order_reviews': clean_order_reviews,
        'products': clean_products,
        'sellers': clean_sellers,
        'geolocation': clean_geolocation,
        'category_name_translation': clean_category_translation,
    }

    print('=' * 60)
    print('开始数据清洗')
    print('=' * 60)

    cleaned = {}
    for name, clean_func in CLEAN_FUNCTIONS.items():
        cleaned[name] = clean_func(dfs[name])

    print('\n' + '=' * 60)
    print('保存清洗后数据')
    print('=' * 60)
    for name, df in cleaned.items():
        path = OUTPUT_DIR / f'{name}_clean.parquet'
        df.to_parquet(path, index=False)
        print(f'已保存: {path}  ({len(df)} 行, {len(df.columns)} 列)')

    print('\n全部清洗完成！')


if __name__ == '__main__':
    main()