import os
from dotenv import load_dotenv

import pandas as pd

from sqlalchemy import create_engine
from phik import phik_matrix


class DataProcessor:
    def load_data(self):
        load_dotenv()

        db_user = os.getenv('DB_USER')
        db_pwd = os.getenv('DB_PWD')
        db_host = os.getenv('DB_HOST')
        db_port = os.getenv('DB_PORT')
        db_name = os.getenv('DB_NAME')

        db_config = {
            'user': db_user,
            'pwd': db_pwd,
            'host': db_host,
            'port': db_port,
            'db': db_name
        }

        connection_string = 'postgresql+psycopg2://{}:{}@{}:{}/{}'.format(
            db_config['user'],
            db_config['pwd'],
            db_config['host'],
            db_config['port'],
            db_config['db'],
        )

        engine = create_engine(connection_string)

        query = '''
            SELECT p.user_id,
            p.device_type_canonical,
            p.order_id,
            p.created_dt_msk AS order_dt,
            p.created_ts_msk AS order_ts,
            p.currency_code,
            p.revenue,
            p.tickets_count,
            p.created_dt_msk::date - LAG(p.created_dt_msk::date, 1, NULL) OVER (PARTITION BY user_id ORDER BY p.created_dt_msk) AS days_since_prev,
            p.event_id,
            e.event_name_code AS event_name,
            e.event_type_main,
            p.service_name,
            r.region_name,
            c.city_name
            FROM afisha.purchases AS p
            INNER JOIN afisha.events AS e USING(event_id)
            INNER JOIN afisha.city AS c USING(city_id)
            INNER JOIN afisha.regions AS r USING(region_id)
            WHERE p.device_type_canonical IN ('desktop', 'mobile') AND e.event_type_main != 'фильм'
            ORDER BY p.user_id
        '''

        df = pd.read_sql_query(query, con=engine)

        return df

    def load_file_exchange_rates(self, file):
        df_tenge = pd.read_csv(file)

        return df_tenge

    def preprocess_data(self, df, exchange_rates_file):
        # конвертация валют
        df_tenge = self.load_file_exchange_rates(exchange_rates_file)

        df_tenge["data"] = pd.to_datetime(df_tenge["data"])
        df_currency_conversion = pd.merge(df[df['currency_code'] == 'kzt'], df_tenge, left_on="order_dt", right_on="data", how="inner")

        df_currency_conversion['revenue_rub'] = df_currency_conversion['revenue'] * df_currency_conversion['curs'] / df_currency_conversion['nominal']

        df = pd.merge(df, df_currency_conversion[['order_id', 'revenue_rub']], on='order_id', how='left')

        df['revenue_rub'] = df['revenue_rub'].fillna(df['revenue'])

        # приведение типов
        df = df.astype({
            'device_type_canonical': 'category',
            'currency_code': 'category',
            'event_type_main': 'category'
        })

        df['tickets_count'] = pd.to_numeric(df['tickets_count'], errors='coerce', downcast='integer')
        df['days_since_prev'] = pd.to_numeric(df['days_since_prev'], errors='coerce', downcast='float')

        # базовая чистка
        q99 = df['revenue_rub'].quantile(0.99)
        df = df[(df['revenue_rub'] <= q99) & (df['revenue_rub'] >= 0)].copy()

        df = df.sort_values(by=[
            'user_id', 
            'order_ts', 
            'order_id'
        ]).drop_duplicates(subset=[
            'user_id', 
            'device_type_canonical', 
            'order_dt', 
            'order_ts',
            'currency_code', 
            'revenue', 
            'tickets_count', 
            'event_id', 
            'event_name', 
            'event_type_main', 
            'service_name',
            'region_name', 
            'city_name', 
            'revenue_rub'
        ], keep='first').reset_index(drop=True)

        df['days_since_prev'] = df.groupby('user_id')['order_dt'].diff().dt.days

        return df

    def create_user_profile(self, df):
        df_sorted = df.sort_values(by='order_ts').reset_index(drop=True)
        df_agg = df_sorted.groupby('user_id', as_index=False).agg(
            orders_count=('order_id', 'count'),
            avg_revenue_rub=('revenue_rub', 'mean'),
            avg_days_since_prev=('days_since_prev', 'mean'),
        )

        df_first_orders = df_sorted.drop_duplicates(subset=['user_id'], keep='first').rename(columns={'order_ts': 'first_order_ts'})
        df_last_orders = df_sorted.drop_duplicates(subset=['user_id'], keep='last').rename(columns={'order_ts': 'last_order_ts'})

        df_user_profile = df_first_orders[['user_id', 'first_order_ts','device_type_canonical', 'region_name', 'event_type_main']].reset_index(drop=True)
        df_user_profile = df_user_profile.merge(df_last_orders[['user_id', 'last_order_ts']], on='user_id', how='left')
        df_user_profile = df_user_profile.merge(df_agg, on='user_id', how='left')
        df_user_profile['is_two'] = df_user_profile['orders_count'] >= 2

        # Фильтрация аномальных значений
        p99 = df_user_profile['orders_count'].quantile(0.99)
        df_user_profile = df_user_profile[df_user_profile['orders_count'] <= p99].copy()

        return df_user_profile

    def calculate_retention_and_test_hypotheses(self, df):
        # retention
        segments = ['event_type_main', 'device_type_canonical', 'region_name']

        retention = {}

        for elem in segments:
            if elem == 'region_name':
                retention[elem] = {
                    'count': df[elem].value_counts().head(10),
                    'share': df[elem].value_counts(normalize=True).head(10),
                    'is_two': df[df[elem].isin(
                        df[elem].value_counts().head(10).index
                    )].groupby(elem)['is_two'].value_counts(normalize=True).unstack(fill_value=0).head(10)
                }
            else:
                retention[elem] = {
                    'count': df[elem].value_counts(),
                    'share': df[elem].value_counts(normalize=True),
                    'is_two': df.groupby(elem)['is_two'].value_counts(normalize=True).unstack(fill_value=0)
                }

        # проверка гипотез
        df_hypothesis_1 = df.groupby('event_type_main')['is_two'].agg(['count', 'mean']).reset_index()

        df_hypothesis_1_result = df_hypothesis_1[(df_hypothesis_1['event_type_main'] == 'спорт') | (df_hypothesis_1['event_type_main'] == 'концерты')]

        sport_mean = df_hypothesis_1_result[df_hypothesis_1_result['event_type_main'] == 'спорт']['mean'].values[0]
        concert_mean = df_hypothesis_1_result[df_hypothesis_1_result['event_type_main'] == 'концерты']['mean'].values[0]

        df_hypothesis_2 = df.groupby('region_name')['is_two'].agg(['count', 'mean']).reset_index().sort_values(by='count', ascending=False)

        df_hypothesis_2_result = df_hypothesis_2.head(10)

        return {
            'retention': retention,
            'hypotheses': [sport_mean > concert_mean, df_hypothesis_2_result['mean'].is_monotonic_decreasing]
        }

    def get_order_segment(self, count):
        if count == 1:
            return '1 заказ'
        elif count == 2:
            return '2 заказа'
        elif 3 <= count <= 4:
            return 'от 3 до 4 заказов (оба значения включительно)'
        else:
            return 'от 5 и выше'

    def make_correlation_analysis(self, df):
        df['day_name'] = pd.to_datetime(df['first_order_ts']).dt.day_name()

        matrix = df[[
            'device_type_canonical',
            'region_name',
            'event_type_main',
            'orders_count',
            'avg_revenue_rub',
            'avg_days_since_prev',
            'is_two',
            'day_name'
        ]].phik_matrix(interval_cols=[
            'orders_count',
            'avg_revenue_rub',
            'avg_days_since_prev'
        ])['orders_count']

        df['orders_segment'] = df['orders_count'].apply(self.get_order_segment)

        matrix_v2 = df[[
            'device_type_canonical',
            'region_name',
            'event_type_main',
            'orders_count',
            'avg_revenue_rub',
            'avg_days_since_prev',
            'day_name',
            'orders_segment'
        ]].phik_matrix(interval_cols=[
            'orders_count',
            'avg_revenue_rub',
            'avg_days_since_prev'
        ])[['orders_segment']]

        return matrix_v2
