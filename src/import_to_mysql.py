import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text

PROCESSED_DIR = Path(r'D:\workspace\trae\data_analysis2\data\processed')
MYSQL_CONFIG = 'mysql+pymysql://root:123456@localhost:3306'

engine = create_engine(MYSQL_CONFIG)

with engine.connect() as conn:
    conn.execute(text("CREATE DATABASE IF NOT EXISTS olist_analysis CHARACTER SET utf8mb4"))
    print('Database olist_analysis ready')

engine = create_engine(f'{MYSQL_CONFIG}/olist_analysis')

tables = {
    'olist_orders': 'orders_clean.parquet',
    'olist_customers': 'customers_clean.parquet',
    'olist_order_items': 'order_items_clean.parquet',
    'olist_order_payments': 'order_payments_clean.parquet',
    'olist_order_reviews': 'order_reviews_clean.parquet',
    'olist_products': 'products_clean.parquet',
    'olist_sellers': 'sellers_clean.parquet',
    'olist_geolocation': 'geolocation_clean.parquet',
    'olist_category_translation': 'category_name_translation_clean.parquet',
    'olist_rfm_segments': 'rfm_segments.parquet',
}

for table_name, parquet_file in tables.items():
    print(f'Importing {table_name}...')
    df = pd.read_parquet(PROCESSED_DIR / parquet_file)

    for col in df.select_dtypes(include='datetime64').columns:
        df[col] = df[col].astype('datetime64[ns]')

    df.to_sql(table_name, engine, if_exists='replace', index=False, chunksize=1000)
    print(f'  -> {len(df)} rows imported')

print('All tables imported successfully!')