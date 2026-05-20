import pandas as pd
from pathlib import Path

PROCESSED = Path(r'D:\workspace\trae\data_analysis2\data\processed')
OUTPUT = Path(r'D:\workspace\trae\data_analysis2\data\for_tableau')
OUTPUT.mkdir(exist_ok=True)

files = {
    'orders.csv': 'orders_clean.parquet',
    'customers.csv': 'customers_clean.parquet',
    'order_items.csv': 'order_items_clean.parquet',
    'payments.csv': 'order_payments_clean.parquet',
    'reviews.csv': 'order_reviews_clean.parquet',
    'products.csv': 'products_clean.parquet',
    'sellers.csv': 'sellers_clean.parquet',
    'geolocation.csv': 'geolocation_clean.parquet',
    'category_translation.csv': 'category_name_translation_clean.parquet',
    'rfm_segments.csv': 'rfm_segments.parquet',
}

for csv_name, parquet_file in files.items():
    df = pd.read_parquet(PROCESSED / parquet_file)
    for col in df.select_dtypes('datetime64').columns:
        df[col] = df[col].astype(str)
    df.to_csv(OUTPUT / csv_name, index=False)
    print(f'{csv_name} saved ({len(df)} rows)')

print('All CSV files exported!')