import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_DIR = Path(r'D:\workspace\trae\data_analysis2\data\processed')
ML_DIR = Path(r'D:\workspace\trae\data_analysis2\outputs\ml')
ML_DIR.mkdir(parents=True, exist_ok=True)


def task1_delivery_prediction():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    features = pd.read_parquet(PROCESSED_DIR / 'features.parquet')
    cols = ['purchase_year', 'purchase_month', 'purchase_hour', 'purchase_dayofweek',
            'total_price', 'total_freight', 'item_count', 'avg_price', 'max_price',
            'total_payment', 'payment_count', 'max_installments',
            'has_credit_card', 'has_boleto', 'has_voucher', 'has_debit_card',
            'unique_categories', 'total_weight', 'unique_sellers', 'same_state']
    X = features[cols].fillna(0)
    y = features['on_time']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    yp = rf.predict(X_te)
    yprob = rf.predict_proba(X_te)[:, 1]

    res = pd.DataFrame([{
        'model': 'Random Forest', 'accuracy': round(accuracy_score(y_te, yp), 4),
        'precision': round(precision_score(y_te, yp), 4),
        'recall': round(recall_score(y_te, yp), 4),
        'f1': round(f1_score(y_te, yp), 4),
        'roc_auc': round(roc_auc_score(y_te, yprob), 4),
    }])
    print('TASK 1: Delivery Prediction')
    print(res.to_string(index=False))
    res.to_csv(ML_DIR / 'task1_results.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, yp, ax=axes[0], cmap='Blues', values_format='d')
    axes[0].set_title('Confusion Matrix', fontweight='bold')
    fi = pd.DataFrame({'feature': cols, 'importance': rf.feature_importances_})
    fi = fi.sort_values('importance', ascending=False).head(12)
    axes[1].barh(fi['feature'][::-1], fi['importance'][::-1], color='#2E86AB')
    axes[1].set_title('Feature Importances', fontweight='bold')
    plt.tight_layout()
    plt.savefig(ML_DIR / 'task1_delivery_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()


def task2_ltv_prediction():
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    features = pd.read_parquet(PROCESSED_DIR / 'features.parquet')
    from sklearn.preprocessing import LabelEncoder

    cust = features.groupby('customer_id').agg(
        total_spent=('total_price', 'sum'), order_count=('order_id', 'nunique'),
        avg_freight=('total_freight', 'mean'), avg_items=('item_count', 'mean'),
        avg_installments=('max_installments', 'mean'), has_credit=('has_credit_card', 'max'),
        avg_review=('avg_review_score', 'mean'), avg_delivery=('delivery_time_days', 'mean'),
        on_time_rate=('on_time', 'mean'), unique_cats=('unique_categories', 'mean'),
        state=('customer_state', 'first'),
    ).reset_index()
    cust = cust[cust['total_spent'] <= cust['total_spent'].quantile(0.99)].copy()
    cust['state_enc'] = LabelEncoder().fit_transform(cust['state'])

    cols = ['order_count', 'avg_freight', 'avg_items', 'avg_installments', 'has_credit',
            'avg_review', 'avg_delivery', 'on_time_rate', 'unique_cats', 'state_enc']
    X = cust[cols].fillna(0).replace([np.inf, -np.inf], 0)
    y = cust['total_spent']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=80, max_depth=8, min_samples_leaf=10, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    yp = rf.predict(X_te)
    mae, rmse, r2 = mean_absolute_error(y_te, yp), np.sqrt(mean_squared_error(y_te, yp)), r2_score(y_te, yp)
    print(f'TASK 2: LTV - MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}')
    pd.DataFrame([{'model': 'Random Forest', 'mae': round(mae, 2), 'rmse': round(rmse, 2), 'r2': round(r2, 4)}]
                 ).to_csv(ML_DIR / 'task2_results.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(y_te, yp, alpha=0.3, s=3, color='#2E86AB')
    lims = [min(y_te.min(), yp.min()), max(y_te.max(), yp.max())]
    axes[0].plot(lims, lims, 'r--', lw=1.5)
    axes[0].set_xlabel('Actual LTV')
    axes[0].set_ylabel('Predicted LTV')
    axes[0].set_title(f'LTV Prediction (R2={r2:.3f})', fontweight='bold')
    axes[0].grid(alpha=0.3)

    fi = pd.DataFrame({'feat': cols, 'imp': rf.feature_importances_}).sort_values('imp', ascending=False)
    axes[1].barh(fi['feat'][:10][::-1], fi['imp'][:10][::-1], color='#A23B72')
    axes[1].set_title('Feature Importances', fontweight='bold')
    plt.tight_layout()
    plt.savefig(ML_DIR / 'task2_ltv_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()


def task3_score_prediction():
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    features = pd.read_parquet(PROCESSED_DIR / 'features.parquet')
    scored = features[features['avg_review_score'].notna()].copy()
    scored['score'] = scored['avg_review_score'].round(0).astype(int).clip(1, 5)

    cols = ['purchase_year', 'purchase_month', 'purchase_hour', 'purchase_dayofweek',
            'total_price', 'total_freight', 'item_count', 'avg_price', 'max_price',
            'total_payment', 'payment_count', 'max_installments',
            'has_credit_card', 'has_boleto', 'unique_categories', 'total_weight',
            'unique_sellers', 'same_state', 'delivery_time_days', 'on_time']
    X = scored[cols].fillna(0)
    y = scored['score']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=10,
                                 class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    yp = rf.predict(X_te)
    acc, f1w = accuracy_score(y_te, yp), f1_score(y_te, yp, average='weighted')
    print(f'TASK 3: Score - Acc={acc:.4f}, F1={f1w:.4f}')
    pd.DataFrame([{'model': 'Random Forest', 'accuracy': round(acc, 4), 'f1_weighted': round(f1w, 4)}]
                 ).to_csv(ML_DIR / 'task3_results.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, yp, ax=axes[0], cmap='Blues', values_format='d')
    axes[0].set_title(f'Confusion Matrix (Acc={acc:.3f})', fontweight='bold')
    fi = pd.DataFrame({'feat': cols, 'imp': rf.feature_importances_}).sort_values('imp', ascending=False)
    axes[1].barh(fi['feat'][:10][::-1], fi['imp'][:10][::-1], color='#F18F01')
    axes[1].set_title('Feature Importances', fontweight='bold')
    plt.tight_layout()
    plt.savefig(ML_DIR / 'task3_score_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    task1_delivery_prediction()
    task2_ltv_prediction()
    task3_score_prediction()
    print('All ML tasks complete!')