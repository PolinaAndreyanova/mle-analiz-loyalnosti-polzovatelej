from src.processing import DataProcessor


if __name__ == '__main__':
    dp = DataProcessor()

    df = dp.load_data()

    preprocess_df = dp.preprocess_data(df, './data/final_tickets_tenge_df.csv')

    user_profile_df = dp.create_user_profile(preprocess_df)

    retention_and_hypotheses = dp.calculate_retention_and_test_hypotheses(user_profile_df)

    correlation_analysis = dp.make_correlation_analysis(user_profile_df)

    print(f'''
        Исходные данные: выгружено {len(df)} заказов.\n
        Обработка данных: выручку в тенге перевели в рубли, убрали выбросы и отрицательные значения, размер уменьшился до {len(preprocess_df)}.\n
        Профиль пользователей: сформирован для {len(user_profile_df)} пользователей, исключены аномальные значения по числу заказов.\n
        По всем признакам пользователи распределены неравномерно по сегментам и есть выраженные «точки входа»:
        В типах мероприятий это - {', '.join(retention_and_hypotheses['retention']['event_type_main']['count'].index[:3].tolist())}.
        В устройствах - {retention_and_hypotheses['retention']['device_type_canonical']['count'].index[0]}.
        В регионах - {', '.join(retention_and_hypotheses['retention']['region_name']['count'].index[:3].tolist())}.\n
        "Точки входа" возвратов пользователей:
        В типах мероприятий это - {', '.join(retention_and_hypotheses['retention']['event_type_main']['is_two'].sort_values(by=True, ascending=False).index[:3].tolist())}.
        В устройствах - {retention_and_hypotheses['retention']['device_type_canonical']['is_two'].sort_values(by=True, ascending=False).index[0]}.
        В регионах - {', '.join(retention_and_hypotheses['retention']['region_name']['is_two'].sort_values(by=True, ascending=False).index[:3].tolist())}.\n
        Гипотеза 1. Тип мероприятия влияет на вероятность возврата на Яндекс Афишу: пользователи, которые совершили первый заказ на спортивные мероприятия, совершают повторный заказ чаще, чем пользователи, оформившие свой первый заказ на концерты. ({retention_and_hypotheses['hypotheses'][0]})
        Гипотеза 2. В регионах, где больше всего пользователей посещают мероприятия, выше доля повторных заказов, чем в менее активных регионах. ({retention_and_hypotheses['hypotheses'][1]})\n
        Корреляционный анализ между признаками профиля пользователя и числом заказов показал наибольшую связь с {', '.join(correlation_analysis.sort_values(by='orders_segment', ascending=False).index[1:3].tolist())}.\n
        Рекомендации: фокусироваться на сегментах с низкой долей возвратов и использовать в модели прогнозирования признаки из корреляционного анализа.
    ''')