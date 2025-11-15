import streamlit as st
import numpy as np
import pandas as pd
import altair as alt


# -----------------------------
# LÓGICA DE SIMULACIÓN
# -----------------------------
def generate_cpu_usage(duration: float, dt: float,
                       scenario: str, noise_level: float):
    """
    Genera una simulación de uso de CPU (%)
    en función del tiempo t (segundos).

    duration: duración total en segundos.
    dt: paso de tiempo.
    scenario: "Baja", "Media", "Alta".
    noise_level: 0.0 a 1.0 (controla la cantidad de ruido).
    """
    t = np.arange(0, duration + dt, dt)
    n = len(t)

    # Nivel de plateau según escenario
    if scenario == "Baja":
        plateau = 50
    elif scenario == "Media":
        plateau = 75
    else:  # "Alta"
        plateau = 95

    base = np.zeros_like(t, dtype=float)

    # Definimos segmentos como fracciones del tiempo total
    i1 = int(0.2 * n)   # reposo inicial
    i2 = int(0.35 * n)  # subida
    i3 = int(0.75 * n)  # plateau
    i4 = int(0.9 * n)   # bajada

    # 1) Reposo inicial (5% a 10%)
    base[:i1] = np.linspace(5, 10, max(i1, 1))

    # 2) Subida desde ~10% hasta plateau
    base[i1:i2] = np.linspace(10, plateau, max(i2 - i1, 1))

    # 3) Plateau
    base[i2:i3] = plateau

    # 4) Bajada desde plateau hasta ~15%
    base[i3:i4] = np.linspace(plateau, 15, max(i4 - i3, 1))

    # 5) Cola final (15% a 10%)
    base[i4:] = np.linspace(15, 10, max(n - i4, 1))

    # Ruido gaussiano
    rng = np.random.default_rng()
    noise_amplitude = noise_level * 10.0  # hasta ±10% aprox
    noise = rng.normal(loc=0.0,
                       scale=noise_amplitude,
                       size=t.shape)

    y = base + noise
    y = np.clip(y, 0, 100)  # siempre entre 0% y 100%

    return t, y


# -----------------------------
# DERIVADAS E INTEGRALES
# -----------------------------
def approximate_derivative_series(t: np.ndarray, y: np.ndarray):
    """
    Aproxima la derivada y'(t) para toda la serie
    usando diferencias centrales (y hacia adelante/atrás en los bordes).
    """
    n = len(t)
    if n < 2:
        return np.zeros_like(t)

    dt = t[1] - t[0]
    deriv = np.zeros_like(y, dtype=float)

    # Borde inicial
    deriv[0] = (y[1] - y[0]) / dt
    # Diferencias centrales
    deriv[1:-1] = (y[2:] - y[:-2]) / (2 * dt)
    # Borde final
    deriv[-1] = (y[-1] - y[-2]) / dt

    return deriv


def derivative_at(t: np.ndarray, deriv: np.ndarray, t0: float):
    """
    Devuelve la derivada en el punto más cercano a t0.
    Retorna (valor_derivada, t_real_usado).
    """
    idx = int(np.argmin(np.abs(t - t0)))
    return deriv[idx], t[idx]


def integral_on_interval(t: np.ndarray, y: np.ndarray,
                         a: float, b: float):
    """
    Calcula la integral de y(t) entre a y b mediante la
    regla del trapecio, y el promedio en ese intervalo.
    Devuelve (area, promedio).
    """
    if b <= a:
        return 0.0, np.nan

    mask = (t >= a) & (t <= b)
    t_sel = t[mask]
    y_sel = y[mask]

    if len(t_sel) < 2:
        return 0.0, np.nan

    area = np.trapz(y_sel, t_sel)
    avg = area / (b - a)
    return area, avg


# -----------------------------
# INTERFAZ STREAMLIT
# -----------------------------
def main():
    st.set_page_config(
        page_title="Simulador CPU: Derivadas e Integrales",
        layout="wide"
    )

    st.title("Simulador de uso de CPU con Cálculo Diferencial e Integral")
    st.markdown(
        """
        Esta aplicación simula el **porcentaje de uso de CPU** de un computador
        a lo largo del tiempo y permite analizar:

        - La **tasa de cambio** del uso de CPU mediante la derivada.  
        - El **uso acumulado** y el **promedio** mediante la integral
          (área bajo la curva).
        """
    )

    # --------- CONTROLES EN LA BARRA LATERAL ----------
    st.sidebar.header("Parámetros de simulación")

    duration = st.sidebar.selectbox(
        "Duración de la simulación (segundos)",
        options=[30, 60, 90],
        index=1
    )

    dt = st.sidebar.select_slider(
        "Paso de tiempo dt (segundos)",
        options=[0.2, 0.5, 1.0],
        value=0.5
    )

    scenario = st.sidebar.selectbox(
        "Escenario de carga",
        options=["Baja", "Media", "Alta"],
        index=1
    )

    noise_level = st.sidebar.slider(
        "Nivel de ruido (irregularidad)",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05
    )

    # --------- BOTONES PRINCIPALES ----------
    col_sim, col_reset = st.columns(2)

    with col_sim:
        if st.button("Iniciar / actualizar simulación"):
            t, y = generate_cpu_usage(
                duration=float(duration),
                dt=float(dt),
                scenario=scenario,
                noise_level=float(noise_level)
            )
            df = pd.DataFrame({"t": t, "cpu": y})

            st.session_state["cpu_df"] = df
            st.session_state["dt"] = float(dt)
            # Limpiamos resultados anteriores
            st.session_state.pop("deriv_series", None)
            st.session_state.pop("derivative_result", None)
            st.session_state.pop("integral_result", None)

    with col_reset:
        if st.button("Reiniciar simulación"):
            for key in [
                "cpu_df", "dt",
                "deriv_series",
                "derivative_result",
                "integral_result"
            ]:
                st.session_state.pop(key, None)
            st.success("Simulación reiniciada. Configura parámetros y vuelve a simular.")

    # --------- GRÁFICO PRINCIPAL ----------
    st.subheader("Curva de uso de CPU en el tiempo")

    if "cpu_df" in st.session_state:
        df = st.session_state["cpu_df"]

        chart = (
            alt.Chart(df)
            .mark_line()
            .encode(
                x=alt.X("t", title="Tiempo (s)"),
                y=alt.Y("cpu", title="Uso de CPU (%)")
            )
            .properties(height=300)
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("Haz clic en **Iniciar / actualizar simulación** para generar datos de uso de CPU.")

    # --------- ANÁLISIS CON DERIVADAS ----------
    st.subheader("Análisis con derivadas (tasa de cambio del uso de CPU)")

    if "cpu_df" not in st.session_state:
        st.info("Primero genera una simulación para analizar la derivada.")
    else:
        df = st.session_state["cpu_df"]
        t = df["t"].to_numpy()
        y = df["cpu"].to_numpy()

        # Derivada en toda la serie (la calculamos una vez)
        if "deriv_series" not in st.session_state:
            deriv_series = approximate_derivative_series(t, y)
            st.session_state["deriv_series"] = deriv_series
        else:
            deriv_series = st.session_state["deriv_series"]

        # Slider para elegir t0
        t0 = st.slider(
            "Selecciona un instante t₀ (s) para evaluar la derivada",
            float(t.min()),
            float(t.max()),
            float(np.median(t)),
            step=float(st.session_state.get("dt", t[1] - t[0]))
        )

        if st.button("Calcular derivada en t₀"):
            deriv_value, t_near = derivative_at(t, deriv_series, t0)
            st.session_state["derivative_result"] = {
                "t0": t0,
                "t_near": t_near,
                "value": deriv_value
            }

        if "derivative_result" in st.session_state:
            res = st.session_state["derivative_result"]
            st.markdown(
                f"""
                **Resultado numérico:**  
                En \(t \\approx {res['t_near']:.2f}\) s, la tasa de cambio del uso
                de CPU es aproximadamente **{res['value']:.2f} %/s**.
                """
            )

            deriv_df = pd.DataFrame({"t": t, "deriv": deriv_series})

            deriv_chart = (
                alt.Chart(deriv_df)
                .mark_line()
                .encode(
                    x=alt.X("t", title="Tiempo (s)"),
                    y=alt.Y("deriv",
                            title="Derivada del uso de CPU (% por segundo)")
                )
                .properties(height=250)
            )

            st.altair_chart(deriv_chart, use_container_width=True)

    # --------- ANÁLISIS CON INTEGRALES ----------
    st.subheader("Análisis con integrales (área bajo la curva)")

    if "cpu_df" not in st.session_state:
        st.info("Primero genera una simulación para analizar la integral.")
    else:
        df = st.session_state["cpu_df"]
        t = df["t"].to_numpy()
        y = df["cpu"].to_numpy()

        interval = st.slider(
            "Selecciona el intervalo de tiempo [a, b] (segundos)",
            float(t.min()),
            float(t.max()),
            (float(t.min()), float(t.max())),
            step=float(st.session_state.get("dt", t[1] - t[0]))
        )

        if st.button("Calcular área bajo la curva y uso promedio"):
            a, b = interval
            if b <= a:
                st.error("Debes elegir un intervalo con b > a.")
            else:
                area, avg = integral_on_interval(t, y, a, b)
                st.session_state["integral_result"] = {
                    "a": a,
                    "b": b,
                    "area": area,
                    "avg": avg
                }

        if "integral_result" in st.session_state:
            res = st.session_state["integral_result"]
            a = res["a"]
            b = res["b"]
            area = res["area"]
            avg = res["avg"]

            st.markdown(
                f"""
                - **Área bajo la curva entre {a:.2f} y {b:.2f} s:**  
                  \\( \\displaystyle \\int_{{{a:.2f}}}^{{{b:.2f}}} f(t)\\,dt
                  \\approx {area:.2f}\\; \\%\\cdot s \\)

                - **Uso promedio de CPU en ese intervalo:**  
                  \\( f_{{\\text{{prom}}}} = \\frac{{1}}{{{b-a:.2f}}}
                  \\int_{{{a:.2f}}}^{{{b:.2f}}} f(t)\\,dt
                  \\approx {avg:.2f}\\% \\)
                """
            )

            # Gráfico con área sombreada
            mask = (t >= a) & (t <= b)
            area_df = pd.DataFrame({"t": t[mask], "cpu": y[mask]})

            base_chart = (
                alt.Chart(df)
                .mark_line()
                .encode(
                    x=alt.X("t", title="Tiempo (s)"),
                    y=alt.Y("cpu", title="Uso de CPU (%)")
                )
            )

            area_chart = (
                alt.Chart(area_df)
                .mark_area(opacity=0.3)
                .encode(
                    x="t",
                    y="cpu"
                )
            )

            st.altair_chart(base_chart + area_chart, use_container_width=True)


if __name__ == "__main__":
    main()
