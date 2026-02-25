from datetime import timedelta
from utils.helpers import log_execution_time


class DataTransformer:
    def __init__(self, churn_window_days=90):
        self.churn_window_days = churn_window_days

    @log_execution_time
    def create_churn_labels(self, df, reference_date=None):
        if reference_date is None:
            reference_date = df['datemi'].max()

        last_purchases = df.groupby('codcli')['datemi'].max().reset_index()
        last_purchases.columns = ['codcli', 'last_purchase_date']

        last_purchases['days_since_last_purchase'] = (reference_date - last_purchases['last_purchase_date']).dt.days

        last_purchases['churned'] = last_purchases['days_since_last_purchase'] > self.churn_window_days

        return last_purchases[['codcli', 'churned']]

    @log_execution_time
    def create_rfm_features(self, df, reference_date=None):
        if reference_date is None:
            reference_date = df['datemi'].max()

        recency = df.groupby('codcli')['datemi'].max().reset_index()
        recency['recency_days'] = (reference_date - recency['datemi']).dt.days

        frequency = df.groupby('codcli').agg(
            total_purchases=('numnfv', 'nunique'),
            total_invoices=('numnfv', 'count'),
            avg_purchase_interval=('datemi', lambda x: (x.max() - x.min()).days / max(len(x.unique()) - 1, 1))
        ).reset_index()

        monetary = df.groupby('codcli').agg(
            total_revenue=('vlrliq', 'sum'),
            avg_ticket=('vlrliq', 'mean'),
            max_ticket=('vlrliq', 'max'),
            total_products=('qtdfat', 'sum')
        ).reset_index()

        products = df.groupby('codcli').agg(
            unique_products=('codpro', 'nunique'),
            unique_families=('codfam', 'nunique')
        ).reset_index()

        nomcli = df.groupby('codcli')['nomcli'].first().reset_index()

        features = recency.merge(frequency, on='codcli', how='left')
        features = features.merge(monetary, on='codcli', how='left')
        features = features.merge(products, on='codcli', how='left')
        features = features.merge(nomcli, on='codcli', how='left')

        features.drop(columns=['datemi'], inplace=True)

        return features

    @log_execution_time
    def create_seasonality_features(self, df):
        df['month'] = df['datemi'].dt.month
        df['year'] = df['datemi'].dt.year
        df['quarter'] = df['datemi'].dt.quarter

        monthly_pattern = df.groupby(['codcli', 'month']).size().reset_index(name='purchases_in_month')

        top_months = monthly_pattern.sort_values(['codcli', 'purchases_in_month'], ascending=[True, False])
        top_months = top_months.groupby('codcli').head(3).groupby('codcli')['month'].apply(list).reset_index()
        top_months.columns = ['codcli', 'top_months']

        last_3_months = df[df['datemi'] >= df['datemi'].max() - timedelta(days=90)]
        recent_activity = last_3_months.groupby('codcli').size().reset_index(name='recent_purchases')

        total_activity = df.groupby('codcli').size().reset_index(name='total_purchases')

        consistency = recent_activity.merge(total_activity, on='codcli', how='right')
        consistency['recent_ratio'] = consistency['recent_purchases'] / consistency['total_purchases']
        consistency.fillna(0, inplace=True)

        consistency.drop(columns=['total_purchases'], inplace=True)

        return top_months.merge(consistency, on='codcli', how='outer')

    @log_execution_time
    def create_geographic_features(self, df):
        client_location = df.groupby('codcli').agg({
            'sigufs': 'first',
            'cidcli': 'first',
            'tipcli': 'first'
        }).reset_index()

        top_states = client_location['sigufs'].value_counts().nlargest(10).index
        for state in top_states:
            client_location[f'state_{state}'] = (client_location['sigufs'] == state).astype(int)

        client_location['is_company'] = (client_location['tipcli'] == 'J').astype(int)

        return client_location

    @log_execution_time
    def prepare_features_for_model(self, df, reference_date=None):
        if reference_date is None:
            reference_date = df['datemi'].max()

        rfm_features = self.create_rfm_features(df, reference_date)

        seasonality = self.create_seasonality_features(df)

        geographic = self.create_geographic_features(df)

        churn_labels = self.create_churn_labels(df, reference_date)

        final_features = rfm_features.merge(seasonality, on='codcli', how='left')
        final_features = final_features.merge(geographic, on='codcli', how='left')
        final_features = final_features.merge(churn_labels, on='codcli', how='left')

        final_features.fillna({
            'avg_purchase_interval': 999,
            'recent_purchases': 0,
            'recent_ratio': 0,
            'top_months': '[]'
        }, inplace=True)

        return final_features