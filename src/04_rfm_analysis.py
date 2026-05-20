import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PROCESSED_DIR = Path(r'D:\workspace\trae\data_analysis2\data\processed')
OUTPUT_DIR = Path(r'D:\workspace\trae\data_analysis2\outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RFM_DIR = OUTPUT_DIR / 'rfm'
RFM_DIR.mkdir(parents=True, exist_ok=True)


def compute_rfm():
    orders = pd.read_parquet(PROCESSED_DIR / 'orders_clean.parquet')
    items = pd.read_parquet(PROCESSED_DIR / 'order_items_clean.parquet')
    customers = pd.read_parquet(PROCESSED_DIR / 'customers_clean.parquet')

    delivered = orders[orders['order_status'] == 'delivered'].copy()
    merged = delivered.merge(items, on='order_id')
    merged = merged.merge(customers, on='customer_id')

    ref_date = merged['order_purchase_timestamp'].max() + pd.Timedelta(days=1)

    rfm = merged.groupby('customer_unique_id').agg(
        Recency=('order_purchase_timestamp', lambda x: (ref_date - x.max()).days),
        Frequency=('order_id', 'nunique'),
        Monetary=('price', 'sum'),
    ).reset_index()

    print(f'Total unique customers for RFM: {len(rfm)}')
    print(f'RFM ranges:')
    print(f'  Recency: {rfm["Recency"].min()} ~ {rfm["Recency"].max()} days')
    print(f'  Frequency: {rfm["Frequency"].min()} ~ {rfm["Frequency"].max()}')
    print(f'  Monetary: BRL {rfm["Monetary"].min():.2f} ~ {rfm["Monetary"].max():.2f}')

    return rfm


def _rank_score(series, ascending=True):
    ranks = series.rank(method='min')
    max_rank = ranks.max()
    scores = ((ranks - 1) / max_rank * 4 + 1).astype(int).clip(1, 5)
    return scores if ascending else (6 - scores)

def score_rfm(rfm):
    rfm['R_Score'] = _rank_score(rfm['Recency'], ascending=False)
    rfm['F_Score'] = _rank_score(rfm['Frequency'], ascending=True)
    rfm['M_Score'] = _rank_score(rfm['Monetary'], ascending=True)

    rfm['RFM_Score'] = (
        rfm['R_Score'].astype(int) * 100 +
        rfm['F_Score'].astype(int) * 10 +
        rfm['M_Score'].astype(int)
    )
    return rfm


def segment_customers(rfm):
    conditions = [
        (rfm['R_Score'].astype(int) >= 4) & (rfm['F_Score'].astype(int) >= 4),
        (rfm['R_Score'].astype(int) >= 4) & (rfm['F_Score'].astype(int) >= 2) & (rfm['F_Score'].astype(int) <= 3),
        (rfm['R_Score'].astype(int) >= 3) & (rfm['F_Score'].astype(int) >= 3),
        (rfm['R_Score'].astype(int) >= 4) & (rfm['F_Score'].astype(int) == 1),
        (rfm['R_Score'].astype(int) >= 3) & (rfm['F_Score'].astype(int) >= 1) & (rfm['F_Score'].astype(int) <= 2),
        (rfm['R_Score'].astype(int) <= 2) & (rfm['F_Score'].astype(int) >= 3),
        (rfm['R_Score'].astype(int) <= 2) & (rfm['F_Score'].astype(int) >= 1) & (rfm['F_Score'].astype(int) <= 2),
        (rfm['R_Score'].astype(int) <= 2) & (rfm['F_Score'].astype(int) == 1),
    ]
    segment_names = [
        'Champions',
        'Loyal Customers',
        'Potential Loyalists',
        'New Customers',
        'Promising',
        'At Risk',
        'Need Attention',
        'Lost',
    ]
    rfm['Segment'] = np.select(conditions, segment_names, default='Other')

    print(f'\nCustomer Segments:')
    seg_counts = rfm['Segment'].value_counts()
    for seg in segment_names:
        count = seg_counts.get(seg, 0)
        pct = count / len(rfm) * 100
        print(f'  {seg:20s}: {count:>6d} ({pct:>5.1f}%)')

    return rfm


def plot_rfm(rfm):
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    for i, (col, title) in enumerate(zip(
        ['Recency', 'Frequency', 'Monetary'],
        ['Recency Distribution', 'Frequency Distribution', 'Monetary Distribution']
    )):
        ax = axes[0, i]
        vals = rfm[col]
        ax.hist(vals, bins=50, color='#2E86AB', alpha=0.7, edgecolor='white')
        ax.axvline(vals.median(), color='#D32F2F', linestyle='--', linewidth=2,
                   label=f'Median: {vals.median():.1f}')
        ax.axvline(vals.mean(), color='#F18F01', linestyle='--', linewidth=2,
                   label=f'Mean: {vals.mean():.1f}')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel(col)
        ax.set_ylabel('Count')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    seg_order = ['Champions', 'Loyal Customers', 'Potential Loyalists',
                 'New Customers', 'Promising', 'At Risk', 'Need Attention', 'Lost']
    seg_counts = rfm['Segment'].value_counts()
    seg_values = [seg_counts.get(s, 0) for s in seg_order]
    colors = ['#2ECC71', '#27AE60', '#3498DB', '#F39C12', '#F1C40F', '#E67E22', '#E74C3C', '#95A5A6']

    axes[1, 0].barh(seg_order[::-1], seg_values[::-1], color=colors[::-1], edgecolor='white')
    axes[1, 0].set_title('Customer Segments', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Customer Count')
    for i, v in enumerate(seg_values[::-1]):
        axes[1, 0].text(v + 50, i, str(v), va='center', fontsize=10)

    for i, metric in enumerate(['Recency', 'Frequency', 'Monetary']):
        ax = axes[1, 1] if i == 0 else (axes[1, 2] if i == 1 else None)
        if ax is None:
            continue
        avg_metric = rfm.groupby('Segment')[metric].mean().reindex(seg_order)
        colors_seg = [colors[seg_order.index(s)] for s in avg_metric.index]
        ax.bar(avg_metric.index, avg_metric.values, color=colors_seg, edgecolor='white')
        ax.set_title(f'Average {metric} by Segment', fontsize=13, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(alpha=0.3)

    avg_monetary = rfm.groupby('Segment')['Monetary'].mean().reindex(seg_order)
    avg_freq = rfm.groupby('Segment')['Frequency'].mean().reindex(seg_order)
    avg_recency = rfm.groupby('Segment')['Recency'].mean().reindex(seg_order)

    ax = axes[1, 2]
    x = np.arange(len(seg_order))
    w = 0.25
    ax.bar(x - w, avg_recency.values / avg_recency.max(), w, label='Recency (norm)', color='#3498DB', alpha=0.8)
    ax.bar(x, avg_freq.values / avg_freq.max(), w, label='Frequency (norm)', color='#2ECC71', alpha=0.8)
    ax.bar(x + w, avg_monetary.values / avg_monetary.max(), w, label='Monetary (norm)', color='#F39C12', alpha=0.8)
    ax.set_title('RFM Metrics by Segment (Normalized)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(seg_order, rotation=45, ha='right')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RFM_DIR / 'rfm_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    fig2, ax2 = plt.subplots(figsize=(14, 8))
    scatter = ax2.scatter(
        rfm['Recency'], rfm['Monetary'],
        c=rfm['Frequency'], cmap='viridis', alpha=0.4, s=10,
        edgecolors='none'
    )
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Frequency', fontsize=11)
    ax2.set_title('RFM Scatter: Recency vs Monetary (color = Frequency)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Recency (days)')
    ax2.set_ylabel('Monetary (BRL)')
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, rfm['Recency'].quantile(0.98))
    ax2.set_ylim(0, rfm['Monetary'].quantile(0.98))

    plt.tight_layout()
    plt.savefig(RFM_DIR / 'rfm_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print('=' * 60)
    print('RFM Customer Segmentation Analysis')
    print('=' * 60)

    print('\n[1/3] Computing RFM metrics...')
    rfm = compute_rfm()

    print('\n[2/3] Scoring and segmenting customers...')
    rfm = score_rfm(rfm)
    rfm = segment_customers(rfm)

    print('\n[3/3] Generating visualizations...')
    plot_rfm(rfm)

    rfm.to_parquet(PROCESSED_DIR / 'rfm_segments.parquet', index=False)
    print(f'\nRFM results saved to: {PROCESSED_DIR / "rfm_segments.parquet"}')
    print(f'Charts saved to: {RFM_DIR}')

    print('\n' + '=' * 60)
    print('RFM Analysis Complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()