import pandas as pd
from pathlib import Path

DATA_DIR = Path(r'D:\workspace\trae\data_analysis2\data\raw')

FILE_CONFIG = {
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


def load_and_analyze(filepath: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"{'='*60}")
    print(f"数据集: {name}")
    print(f"{'='*60}")
    print(f"形状: {df.shape}")
    print(f"\n前5行:\n{df.head(5)}\n")
    print(f"列信息:")
    df.info()
    print(f"\n描述性统计:\n{df.describe()}\n")
    miss = df.isnull().sum()
    print(f"缺失值统计:\n{miss[miss > 0] if miss.any() else '无缺失值'}\n")
    return df


def main():
    dataframes = {}

    for name, filename in FILE_CONFIG.items():
        filepath = DATA_DIR / filename
        dataframes[name] = load_and_analyze(filepath, name)

    return dataframes


if __name__ == '__main__':
    all_data = main()