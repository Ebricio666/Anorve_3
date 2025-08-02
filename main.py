import streamlit as st
import pandas as pd
import numpy as np
from transformers import pipeline
import torch

st.title("📊 Ranking de docentes por comentarios negativos")

# Cargar archivo
uploaded_file = st.file_uploader("📂 Sube tu archivo CSV con comentarios", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, encoding='utf-8')
    st.success("Archivo cargado exitosamente.")
    st.dataframe(df.head())

    # Selección de rango
    st.subheader("🔢 Filtrar por rango de ID de docentes")
    id_min = int(df['id_docente'].min())
    id_max = int(df['id_docente'].max())

    rango_inicio = st.number_input("🔸 ID inicial", min_value=id_min, max_value=id_max, value=id_min)
    rango_fin = st.number_input("🔸 ID final", min_value=id_min, max_value=id_max, value=id_max)

    if rango_inicio <= rango_fin:
        df = df[(df['id_docente'] >= rango_inicio) & (df['id_docente'] <= rango_fin)]

        # Filtrar comentarios válidos
        comentarios_invalidos = ['.', '-', '', ' ']
        df['comentario_valido'] = ~df['comentarios'].astype(str).str.strip().isin(comentarios_invalidos)
        df_validos = df[df['comentario_valido']].copy()

        # Limpiar comentarios
        df_validos['comentario_limpio'] = (
            df_validos['comentarios']
            .astype(str)
            .str.strip()
            .str.replace(r"[\.\-]", "", regex=True)
            .str.lower()
        )
        df_validos['comentario_limpio'] = df_validos['comentario_limpio'].str[:510]

        # Modelo de sentimiento
        @st.cache_resource
        def cargar_modelo():
            device = 0 if torch.cuda.is_available() else -1
            return pipeline("sentiment-analysis",
                            model="nlptown/bert-base-multilingual-uncased-sentiment",
                            device=device)

        sentiment_pipeline = cargar_modelo()

        with st.spinner("🔍 Analizando sentimientos... puede tardar unos minutos."):
            predicciones = sentiment_pipeline(df_validos['comentario_limpio'].tolist())

        def mapear_sentimiento(label):
            estrellas = int(label.split()[0])
            if estrellas <= 2:
                return "NEG"
            elif estrellas == 3:
                return "NEU"
            else:
                return "POS"

        df_validos['sentimiento'] = [mapear_sentimiento(p['label']) for p in predicciones]

        # Crear resumen por docente
        resumen_list = []
        for docente_id in sorted(df['id_docente'].unique()):
            subset = df[df['id_docente'] == docente_id]
            subset_validos = df_validos[df_validos['id_docente'] == docente_id]

            total_validos = len(subset_validos)
            neg = (subset_validos['sentimiento'] == 'NEG').sum()

            if total_validos > 0:
                proporcion_neg = neg / total_validos
                log_neg = np.log1p(neg)
                indice = proporcion_neg * log_neg
            else:
                proporcion_neg = 0
                log_neg = 0
                indice = 0

            resumen = {
                'ID docente': docente_id,
                'Asignaturas': subset['id_asignatura'].nunique(),
                'Alumnos atendidos': len(subset),
                'Comentarios válidos': total_validos,
                'Comentarios negativos': neg,
                'Neutros': (subset_validos['sentimiento'] == 'NEU').sum(),
                'Positivos': (subset_validos['sentimiento'] == 'POS').sum(),
                'Proporción negativa': round(proporcion_neg, 2),
                'Índice severidad': round(indice, 4)
            }
            resumen_list.append(resumen)

        df_resumen = pd.DataFrame(resumen_list)
        df_resumen = df_resumen.sort_values(by='Índice severidad', ascending=False)

        st.success("✅ Análisis completo.")
        st.subheader("📋 Ranking de docentes")
        st.dataframe(df_resumen)

        # Exportar CSV
        nombre_archivo = f"resumen_docentes_{rango_inicio}_a_{rango_fin}.csv"
        st.download_button(
            label="📥 Descargar resumen CSV",
            data=df_resumen.to_csv(index=False).encode('utf-8'),
            file_name=nombre_archivo,
            mime='text/csv'
        )
    else:
        st.warning("⚠️ El ID inicial debe ser menor o igual al final.")
