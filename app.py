
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Настройка страницы
st.set_page_config(
    page_title="Нейросеть Коррозия",
    page_icon="🛢️",
    layout="wide"
)

# Заголовок
st.title("🛢️ Нейросеть для прогноза коррозии трубопроводов")
st.markdown("---")

# Загрузка модели
@st.cache_resource
def load_model():
    model = joblib.load('rbf_corrosion_model.pkl')
    scaler_X = joblib.load('scaler_X.pkl')
    scaler_Y = joblib.load('scaler_Y.pkl')
    return model, scaler_X, scaler_Y

try:
    model, scaler_X, scaler_Y = load_model()
    st.sidebar.success("✅ Модель готова к работе")
except Exception as e:
    st.sidebar.error(f"❌ Ошибка: {e}")
    st.stop()

# Боковая панель
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/null/pipeline.png", width=80)
    st.title("ℹ️ О модели")
    st.markdown("""
    **Входные параметры:**
    - Удельное сопротивление (ρ, Ом·м)
    - Плотность тока (J, А/м²)
    - Глубина дефекта (d, мм)
    - Длина дефекта (L, мм)
    - pH грунта
    - Температура (T, °C)
    - Влажность (W, %)
    
    **Выходные параметры:**
    - Вероятность разрушения
    - Скорость коррозии
    - Остаточный ресурс
    """)

# Основной интерфейс
st.header("📥 Введите параметры участка")

col1, col2, col3 = st.columns(3)

with col1:
    rho = st.number_input("Удельное сопротивление (Ом·м)", 1.0, 200.0, 30.0)
    ph = st.slider("pH грунта", 3.0, 9.0, 6.5)
    w = st.slider("Влажность (%)", 0, 50, 20)

with col2:
    j = st.number_input("Плотность тока (А/м²)", 0.0, 5.0, 0.5)
    t = st.slider("Температура (°C)", -10, 40, 10)

with col3:
    d = st.number_input("Глубина дефекта (мм)", 0.0, 10.0, 2.0)
    L = st.number_input("Длина дефекта (мм)", 10.0, 300.0, 50.0)

if st.button("🚀 РАССЧИТАТЬ", use_container_width=True):
    
    # Подготовка данных
    input_data = pd.DataFrame({
        'ρ (Ом·м)': [rho],
        'J (А/м²)': [j],
        'd (мм)': [d],
        'L (мм)': [L],
        'pH': [ph],
        'T (°C)': [t],
        'W (%)': [w]
    })
    
    # Прогноз
    input_scaled = scaler_X.transform(input_data.values)
    pred_scaled = model.predict(input_scaled)
    pred = scaler_Y.inverse_transform(pred_scaled)
    
    prob = pred[0][0]
    speed = pred[0][1]
    life = pred[0][2]
    
    # Результаты
    st.markdown("---")
    st.header("📊 РЕЗУЛЬТАТЫ")
    
    col_res1, col_res2, col_res3 = st.columns(3)
    
    with col_res1:
        if prob > 0.8:
            st.error(f"### ⚠️ {prob*100:.1f}%
КРИТИЧЕСКОЕ СОСТОЯНИЕ")
        elif prob > 0.5:
            st.warning(f"### 🔧 {prob*100:.1f}%
ОПАСНОЕ СОСТОЯНИЕ")
        elif prob > 0.2:
            st.info(f"### 📋 {prob*100:.1f}%
СРЕДНИЙ РИСК")
        else:
            st.success(f"### ✅ {prob*100:.1f}%
НОРМА")
    
    with col_res2:
        st.metric("Скорость коррозии", f"{speed:.3f} мм/год")
    
    with col_res3:
        st.metric("Остаточный ресурс", f"{life:.1f} лет")
    
    # Рекомендации
    st.markdown("---")
    st.header("💡 РЕКОМЕНДАЦИИ")
    
    if prob > 0.8:
        st.error("""
        **🔴 НЕМЕДЛЕННЫЙ РЕМОНТ!**
        - Остановить эксплуатацию
        - Провести диагностику
        - Заменить участок
        """)
    elif prob > 0.5:
        st.warning("""
        **🟠 ПЛАНОВЫЙ РЕМОНТ**
        - Ремонт в ближайшие 6 месяцев
        - Усилить контроль
        """)
    elif prob > 0.2:
        st.info("""
        **🟡 НАБЛЮДЕНИЕ**
        - Контроль раз в год
        - Мониторинг параметров
        """)
    else:
        st.success("""
        **🟢 В НОРМЕ**
        - Плановое обслуживание
        - Следующий контроль через 3 года
        """)

# Footer
st.markdown("---")
st.markdown("© Нейросетевая модель для прогнозирования коррозии")
