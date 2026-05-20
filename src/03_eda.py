import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PROCESSED_DIR = Path(r'D:\workspace\trae\data_analysis2\data\processed')
OUTPUT_DIR = Path(r'D:\workspace\trae\data_analysis2\outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_clean_data():
    names = ['orders', 'customers', 'order_items', 'order_payments',
             'order_reviews', 'products', 'sellers', 'geolocation',
             'category_name_translation']
    return {name: pd.read_parquet(PROCESSED_DIR / f'{name}_clean.parquet')
            for name in names}


def eda_orders_trend(orders, order_items, order_payments):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    df = orders[orders['order_status'] == 'delivered'].copy()
    df['year_month'] = df['order_purchase_timestamp'].dt.to_period('M').astype(str)
    monthly_orders = df.groupby('year_month').size()

    axes[0, 0].plot(monthly_orders.index, monthly_orders.values, color='#2E86AB', linewidth=1.5)
    axes[0, 0].set_title('Monthly Order Volume', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Month')
    axes[0, 0].set_ylabel('Order Count')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(alpha=0.3)

    merged = df.merge(order_items, on='order_id')
    monthly_rev = merged.groupby('year_month')['price'].sum()
    axes[0, 1].fill_between(monthly_rev.index, monthly_rev.values, alpha=0.4, color='#A23B72')
    axes[0, 1].plot(monthly_rev.index, monthly_rev.values, color='#A23B72', linewidth=1.5)
    axes[0, 1].set_title('Monthly Revenue', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Month')
    axes[0, 1].set_ylabel('Revenue (BRL)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(alpha=0.3)

    status_counts = orders['order_status'].value_counts()
    colors = sns.color_palette('viridis', len(status_counts))
    axes[1, 0].pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90, textprops={'fontsize': 11})
    axes[1, 0].set_title('Order Status Distribution', fontsize=13, fontweight='bold')

    pay_merged = df.merge(order_payments, on='order_id')
    pay_by_month = pay_merged.groupby('year_month')['payment_value'].sum()
    axes[1, 1].bar(pay_by_month.index, pay_by_month.values, color='#F18F01', alpha=0.8, width=0.7)
    axes[1, 1].set_title('Monthly Payment Volume', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Month')
    axes[1, 1].set_ylabel('Payment (BRL)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_orders_trend.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f'Order time range: {orders["order_purchase_timestamp"].min()} ~ {orders["order_purchase_timestamp"].max()}')
    print(f'Total delivered orders: {len(df)}')
    print(f'Total revenue: BRL {monthly_rev.sum():,.2f}')
    print(f'Average order value: BRL {monthly_rev.sum() / len(df):.2f}')
    print(f'Top 5 order statuses: {status_counts.head().to_dict()}')


def eda_geography(customers, sellers, geolocation):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    cust_by_state = customers['customer_state'].value_counts()
    colors = sns.color_palette('Blues_r', len(cust_by_state))
    axes[0].bar(cust_by_state.index, cust_by_state.values, color=colors, edgecolor='white')
    axes[0].set_title('Customer Distribution by State', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('State')
    axes[0].set_ylabel('Customer Count')
    for i, v in enumerate(cust_by_state.values):
        axes[0].text(i, v + 500, str(v), ha='center', fontsize=8)
    axes[0].tick_params(axis='x', rotation=0)

    seller_by_state = sellers['seller_state'].value_counts()
    axes[1].bar(seller_by_state.index, seller_by_state.values, color=sns.color_palette('Oranges_r', len(seller_by_state)), edgecolor='white')
    axes[1].set_title('Seller Distribution by State', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('State')
    axes[1].set_ylabel('Seller Count')
    for i, v in enumerate(seller_by_state.values):
        axes[1].text(i, v + 20, str(v), ha='center', fontsize=9)

    top_cities = customers['customer_city'].value_counts().head(15)
    axes[2].barh(top_cities.index[::-1], top_cities.values[::-1], color='#2E86AB', alpha=0.8)
    axes[2].set_title('Top 15 Customer Cities', fontsize=13, fontweight='bold')
    axes[2].set_xlabel('Customer Count')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_geography.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f'States with customers: {len(cust_by_state)}')
    print(f'States with sellers: {len(seller_by_state)}')
    print(f'Top 3 customer states: {cust_by_state.head(3).to_dict()}')
    print(f'Top 3 seller states: {seller_by_state.head(3).to_dict()}')


def eda_products(products, order_items, category_trans):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    merged = order_items.merge(products, on='product_id')
    merged = merged.merge(category_trans, on='product_category_name', how='left')
    merged['category_en'] = merged['product_category_name_english'].fillna(merged['product_category_name'])

    cat_revenue = merged.groupby('category_en')['price'].sum().sort_values(ascending=False).head(15)
    axes[0, 0].barh(cat_revenue.index[::-1], cat_revenue.values[::-1], color='#2E86AB', alpha=0.85)
    axes[0, 0].set_title('Top 15 Categories by Revenue', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Revenue (BRL)')

    cat_qty = merged.groupby('category_en').size().sort_values(ascending=False).head(15)
    axes[0, 1].barh(cat_qty.index[::-1], cat_qty.values[::-1], color='#A23B72', alpha=0.85)
    axes[0, 1].set_title('Top 15 Categories by Sales Volume', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Order Item Count')

    axes[1, 0].hist(merged['price'], bins=100, color='#F18F01', alpha=0.7, edgecolor='white')
    axes[1, 0].set_title('Price Distribution', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Price (BRL)')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_xlim(0, merged['price'].quantile(0.99))

    axes[1, 1].hist(merged['product_weight_g'], bins=80, color='#3B8EA5', alpha=0.7, edgecolor='white')
    axes[1, 1].set_title('Product Weight Distribution', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Weight (g)')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_xlim(0, merged['product_weight_g'].quantile(0.99))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_products.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f'Total product categories: {merged["category_en"].nunique()}')
    print(f'Top 3 categories (revenue): {cat_revenue.head(3).to_dict()}')
    print(f'Top 3 categories (volume): {cat_qty.head(3).to_dict()}')
    print(f'Median price: BRL {merged["price"].median():.2f}')
    print(f'Average price: BRL {merged["price"].mean():.2f}')


def eda_payments(order_payments):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    pay_type = order_payments['payment_type'].value_counts()
    colors = sns.color_palette('Set2', len(pay_type))
    axes[0].pie(pay_type.values, labels=pay_type.index, autopct='%1.1f%%',
                colors=colors, startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Payment Type Distribution', fontsize=13, fontweight='bold')

    types = order_payments.groupby('payment_type')['payment_value'].sum().sort_values(ascending=False)
    axes[1].bar(types.index, types.values, color=sns.color_palette('viridis', len(types)), edgecolor='white')
    axes[1].set_title('Total Payment by Type', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Payment Type')
    axes[1].set_ylabel('Total (BRL)')
    axes[1].tick_params(axis='x', rotation=15)

    inst = order_payments[order_payments['payment_installments'] > 0]
    inst_dist = inst.groupby('payment_installments').size().head(20)
    axes[2].bar(inst_dist.index, inst_dist.values, color='#A23B72', alpha=0.8, edgecolor='white')
    axes[2].set_title('Installment Distribution (Top 20)', fontsize=13, fontweight='bold')
    axes[2].set_xlabel('Number of Installments')
    axes[2].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_payments.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f'Payment types: {pay_type.to_dict()}')
    print(f'Average payment value: BRL {order_payments["payment_value"].mean():.2f}')
    print(f'Median payment value: BRL {order_payments["payment_value"].median():.2f}')


def eda_reviews(order_reviews, orders):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    score_counts = order_reviews['review_score'].value_counts().sort_index()
    colors = ['#D32F2F', '#F57C00', '#FBC02D', '#7CB342', '#388E3C']
    axes[0, 0].bar(score_counts.index, score_counts.values, color=colors, edgecolor='white', width=0.6)
    axes[0, 0].set_title('Review Score Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Score')
    axes[0, 0].set_ylabel('Count')
    for i, v in enumerate(score_counts.values):
        axes[0, 0].text(score_counts.index[i], v + 500, str(v), ha='center', fontsize=10)
    axes[0, 0].set_xticks(range(1, 6))

    df = orders.merge(order_reviews, on='order_id')
    delivered = df[df['order_status'] == 'delivered'].copy()
    delivered['delivery_time_days'] = (
        delivered['order_delivered_customer_date'] - delivered['order_purchase_timestamp']
    ).dt.total_seconds() / (24 * 3600)
    delivered = delivered[delivered['delivery_time_days'].between(0, 60)]

    avg_score_by_time = delivered.groupby(
        pd.cut(delivered['delivery_time_days'], bins=20)
    )['review_score'].mean()

    axes[0, 1].plot(range(len(avg_score_by_time)), avg_score_by_time.values,
                    marker='o', color='#2E86AB', linewidth=2, markersize=5)
    axes[0, 1].set_title('Avg Review Score vs Delivery Time', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Delivery Time Bucket (fastest → slowest)')
    axes[0, 1].set_ylabel('Average Score')
    axes[0, 1].set_ylim(1, 5)
    axes[0, 1].grid(alpha=0.3)

    with_msg = order_reviews['review_comment_message'].notna().sum()
    without_msg = order_reviews['review_comment_message'].isna().sum()
    axes[1, 0].pie([with_msg, without_msg], labels=['With Comment', 'Without Comment'],
                   autopct='%1.1f%%', colors=['#4CAF50', '#BDBDBD'],
                   startangle=90, textprops={'fontsize': 11})
    axes[1, 0].set_title('Review Comment Rate', fontsize=13, fontweight='bold')

    avg_score_by_state = delivered.merge(
        pd.read_parquet(PROCESSED_DIR / 'customers_clean.parquet'), on='customer_id'
    ).groupby('customer_state')['review_score'].mean().sort_values()
    axes[1, 1].barh(avg_score_by_state.index, avg_score_by_state.values,
                    color=sns.color_palette('RdYlGn', len(avg_score_by_state)))
    axes[1, 1].set_title('Avg Review Score by State', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Average Score')
    axes[1, 1].set_xlim(1, 5)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_reviews.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f'Percentage of 5-star reviews: {score_counts[5] / len(order_reviews) * 100:.1f}%')
    print(f'Percentage of 1-star reviews: {score_counts[1] / len(order_reviews) * 100:.1f}%')
    avg_delivery = delivered['delivery_time_days'].mean()
    print(f'Average delivery time: {avg_delivery:.1f} days')


def eda_shipping(orders, order_items):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    df = orders[orders['order_status'] == 'delivered'].copy()
    df['delivery_time'] = (
        df['order_delivered_customer_date'] - df['order_purchase_timestamp']
    ).dt.total_seconds() / (24 * 3600)
    df['delay'] = (
        df['order_delivered_customer_date'] - df['order_estimated_delivery_date']
    ).dt.total_seconds() / (24 * 3600)
    df = df[df['delivery_time'].between(0, 60)]

    early = (df['delay'] <= 0).sum()
    late = (df['delay'] > 0).sum()
    axes[0].pie([early, late], labels=[f'On Time/Early\n({early})', f'Late\n({late})'],
                autopct='%1.1f%%', colors=['#4CAF50', '#F44336'],
                startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Delivery On-Time Rate', fontsize=13, fontweight='bold')

    axes[1].hist(df['delivery_time'], bins=80, color='#2E86AB', alpha=0.7, edgecolor='white')
    axes[1].axvline(df['delivery_time'].median(), color='#F18F01', linestyle='--',
                    linewidth=2, label=f'Median: {df["delivery_time"].median():.1f} days')
    axes[1].axvline(df['delivery_time'].mean(), color='#D32F2F', linestyle='--',
                    linewidth=2, label=f'Mean: {df["delivery_time"].mean():.1f} days')
    axes[1].set_title('Delivery Time Distribution', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Delivery Time (days)')
    axes[1].set_ylabel('Count')
    axes[1].legend()
    axes[1].set_xlim(0, 40)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'eda_shipping.png', dpi=150, bbox_inches='tight')
    plt.close()

    on_time_rate = early / (early + late) * 100
    print(f'On-time delivery rate: {on_time_rate:.1f}%')
    print(f'Median delivery time: {df["delivery_time"].median():.1f} days')


def main():
    print('=' * 60)
    print('EDA - Exploratory Data Analysis')
    print('=' * 60)

    data = load_clean_data()

    print('\n' + '-' * 60)
    print('1. Order Time Trend Analysis')
    print('-' * 60)
    eda_orders_trend(data['orders'], data['order_items'], data['order_payments'])

    print('\n' + '-' * 60)
    print('2. Geographic Distribution Analysis')
    print('-' * 60)
    eda_geography(data['customers'], data['sellers'], data['geolocation'])

    print('\n' + '-' * 60)
    print('3. Product & Category Analysis')
    print('-' * 60)
    eda_products(data['products'], data['order_items'], data['category_name_translation'])

    print('\n' + '-' * 60)
    print('4. Payment Analysis')
    print('-' * 60)
    eda_payments(data['order_payments'])

    print('\n' + '-' * 60)
    print('5. Review Score Analysis')
    print('-' * 60)
    eda_reviews(data['order_reviews'], data['orders'])

    print('\n' + '-' * 60)
    print('6. Shipping & Delivery Analysis')
    print('-' * 60)
    eda_shipping(data['orders'], data['order_items'])

    print('\n' + '=' * 60)
    print(f'All EDA charts saved to: {OUTPUT_DIR}')
    print('=' * 60)


if __name__ == '__main__':
    main()