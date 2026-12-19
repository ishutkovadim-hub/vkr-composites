"""
Модуль: app.py
Назначение: Веб-интерфейс для прогнозирования конечных механических свойств
композиционных материалов и рекомендации соотношения «матрица - наполнитель».
Входные данные: сериализованные модели и метаданные из каталога models/.
Выходные данные: расчётные значения модуля упругости (ГПа), прочности (МПа)
и рекомендуемого соотношения «матрица - наполнитель».
"""

import json
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Прогнозирование свойств композиционных материалов',
    layout='wide'
)

MODELS_DIR = 'models'


@st.cache_resource
def load_direct_models():
    """Загружает модели прямой задачи и метаданные признаков."""
    model_el = joblib.load(os.path.join(MODELS_DIR, 'model_elasticity.joblib'))
    model_st = joblib.load(os.path.join(MODELS_DIR, 'model_strength.joblib'))

    with open(os.path.join(MODELS_DIR, 'metadata.json'), 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    return model_el, model_st, metadata


@st.cache_resource
def load_inverse_model():
    """Загружает нейронную сеть и скейлер обратной задачи."""
    from tensorflow import keras
    model_nn = keras.models.load_model(os.path.join(MODELS_DIR, 'model_nn_ratio.keras'))
    scaler_nn = joblib.load(os.path.join(MODELS_DIR, 'scaler_nn_ratio.joblib'))
    return model_nn, scaler_nn


def numeric_field(name, stats, prefix):
    """Создаёт числовое поле ввода с границами из обучающей выборки."""
    low = round(stats['min'], 4)
    high = round(stats['max'], 4)
    med = round(stats['median'], 4)
    step = round(max((high - low) / 100.0, 0.01), 4)

    return st.number_input(
        label=name,
        min_value=float(low * 0.5),
        max_value=float(high * 1.5),
        value=float(med),
        step=float(step),
        format='%.4f',
        help=f'Диапазон в выборке: {low} - {high} (медиана {med})',
        key=f'{prefix}_{name}'
    )


def main():
    st.title('Прогнозирование свойств композиционных материалов')
    st.write('Расчёт механических характеристик и подбор соотношения «матрица - наполнитель».')

    meta_path = os.path.join(MODELS_DIR, 'metadata.json')
    if not os.path.exists(meta_path):
        st.error('Не найден каталог models/. Сначала выполните сохранение моделей в ноутбуке.')
        st.stop()

    model_el, model_st, metadata = load_direct_models()
    stats = metadata['feature_stats']

    with st.sidebar:
        st.subheader('Используемые модели')
        st.write(f"Модуль упругости: {metadata['best_elasticity_model']}")
        st.write(f"Прочность при растяжении: {metadata['best_strength_model']}")
        st.write('Соотношение матрица-наполнитель: MLP (Keras)')
        st.write('По умолчанию подставлены медианные значения выборки (n = 1000).')

    tab_direct, tab_inverse = st.tabs([
        'Прямая задача (прогноз свойств)',
        'Обратная задача (подбор соотношения)'
    ])

    with tab_direct:
        st.subheader('Расчёт модуля упругости и прочности при растяжении')
        col1, col2, col3 = st.columns(3)
        dir_values = {}

        with col1:
            for col_name in [
                'Соотношение матрица-наполнитель',
                'Плотность, кг/м3',
                'модуль упругости, ГПа',
                'Количество отвердителя, м.%'
            ]:
                dir_values[col_name] = numeric_field(col_name, stats[col_name], 'dir')

        with col2:
            for col_name in [
                'Содержание эпоксидных групп,%_2',
                'Температура вспышки, С_2',
                'Поверхностная плотность, г/м2',
                'Потребление смолы, г/м2'
            ]:
                dir_values[col_name] = numeric_field(col_name, stats[col_name], 'dir')

        with col3:
            angle_dir = st.selectbox(
                'Угол нашивки, град',
                options=[0, 90],
                index=0,
                key='dir_angle'
            )
            dir_values['Угол нашивки, град'] = int(angle_dir)

            for col_name in ['Шаг нашивки', 'Плотность нашивки']:
                dir_values[col_name] = numeric_field(col_name, stats[col_name], 'dir')

        if st.button('Рассчитать свойства', type='primary'):
            x_dir = pd.DataFrame([dir_values])[metadata['direct_features']]
            pred_el = float(model_el.predict(x_dir)[0])
            pred_st = float(model_st.predict(x_dir)[0])

            res1, res2 = st.columns(2)
            el_info = stats['Модуль упругости при растяжении, ГПа']
            st_info = stats['Прочность при растяжении, МПа']

            with res1:
                st.metric(
                    label='Модуль упругости при растяжении, ГПа',
                    value=f'{pred_el:.2f}',
                    delta=f"{pred_el - el_info['median']:+.2f} от медианы"
                )
                st.caption(f"Границы выборки: {el_info['min']:.2f} - {el_info['max']:.2f} ГПа")

            with res2:
                st.metric(
                    label='Прочность при растяжении, МПа',
                    value=f'{pred_st:.2f}',
                    delta=f"{pred_st - st_info['median']:+.2f} от медианы"
                )
                st.caption(f"Границы выборки: {st_info['min']:.2f} - {st_info['max']:.2f} МПа")

    with tab_inverse:
        st.subheader('Рекомендация соотношения «матрица - наполнитель»')
        c1, c2, c3 = st.columns(3)
        inv_values = {}

        with c1:
            for col_name in [
                'Модуль упругости при растяжении, ГПа',
                'Прочность при растяжении, МПа',
                'Плотность, кг/м3',
                'модуль упругости, ГПа'
            ]:
                inv_values[col_name] = numeric_field(col_name, stats[col_name], 'inv')

        with c2:
            for col_name in [
                'Количество отвердителя, м.%',
                'Содержание эпоксидных групп,%_2',
                'Температура вспышки, С_2',
                'Поверхностная плотность, г/м2'
            ]:
                inv_values[col_name] = numeric_field(col_name, stats[col_name], 'inv')

        with c3:
            inv_values['Потребление смолы, г/м2'] = numeric_field(
                'Потребление смолы, г/м2', stats['Потребление смолы, г/м2'], 'inv'
            )
            angle_inv = st.selectbox(
                'Угол нашивки, град',
                options=[0, 90],
                index=0,
                key='inv_angle'
            )
            inv_values['Угол нашивки, град'] = int(angle_inv)

            for col_name in ['Шаг нашивки', 'Плотность нашивки']:
                inv_values[col_name] = numeric_field(col_name, stats[col_name], 'inv')

        if st.button('Рассчитать соотношение', type='primary'):
            model_nn, scaler_nn = load_inverse_model()
            x_inv = pd.DataFrame([inv_values])[metadata['inverse_features']]
            x_inv_scaled = scaler_nn.transform(x_inv)
            pred_ratio = float(model_nn.predict(x_inv_scaled, verbose=0).flatten()[0])

            ratio_info = stats['Соотношение матрица-наполнитель']
            st.metric(
                label='Рекомендуемое соотношение «матрица - наполнитель»',
                value=f'{pred_ratio:.4f}',
                delta=f"{pred_ratio - ratio_info['median']:+.4f} от медианы"
            )
            st.caption(
                f"Границы выборки: {ratio_info['min']:.4f} - {ratio_info['max']:.4f} "
                f"(медиана {ratio_info['median']:.4f})"
            )


if __name__ == '__main__':
    main()