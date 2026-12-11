from src.processing import DataProcessor


if __name__ == '__main__':
    dp = DataProcessor()

    df = dp.load_data()

    preprocess_df = dp.preprocess_data(df, './data/final_tickets_tenge_df.csv')

    user_profile_df = dp.create_user_profile(preprocess_df)

    retention_and_hypotheses = dp.calculate_retention_and_test_hypotheses(user_profile_df)

    correlation_analysis = dp.make_correlation_analysis(user_profile_df)

    print('''
        Данные: выгружено 290 611 заказов, выручку в тенге перевели в рубли, убрали выбросы и отрицательные значения.\n
        Профиль пользователей: сформирован для 21 838 пользователей, исключены аномальные значения по числу заказов.\n
        Возврат: чаще возвращаются после выставок, концертов и театров; устройство и день недели не влияют.\n
        Метрики: вернувшиеся тратят 300–800 руб. за заказ и покупают чаще — эти показатели сильнее всего связаны с числом заказов.\n
        Гипотезы и корреляции: гипотезы не подтвердились; ключевые предикторы — интервал между покупками и средний чек.\n
        Рекомендации: фокусироваться на сегментах с низкой долей возвратов, использовать регулярность покупок и средний чек для прогноза.
    ''')