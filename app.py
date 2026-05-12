# =============================================================================
#  PROYECTO: SISTEMA MINE-TO-MILL PARA ANÁLISIS DE FRAGMENTACIÓN POR VOLADURA
# =============================================================================
#  Curso    : Introducción a las Aplicaciones Digitales en Minería
#  Alumno   : [Tu nombre aquí]
#  Docente  : [Nombre del docente]
#  Fecha    : 2025
#
#  Descripción:
#  Aplicativo web interactivo que integra los modelos de Ash (diseño de malla),
#  Kuz-Ram (fragmentación), Bond (energía de molienda) y Monte Carlo
#  (análisis de riesgo) para optimizar el proceso Mine-to-Mill, minimizando
#  el costo combinado de voladura y molienda.
#
#  Módulos implementados:
#    1. Entrada de datos          — Geometría, geomecánica, planta, economía
#    2. Diseño de malla           — Modelo de Ash (Burden, Espaciamiento, Taco)
#    3. Factor de roca            — Índice de Lilly
#    4. Fragmentación             — Modelo Kuz-Ram + curva Rosin-Rammler
#    5. Energía de molienda       — 3ª Ley de Bond
#    6. Riesgo (Monte Carlo)      — 5 000 escenarios, P10/P50/P90
#    7. Economía                  — Costo voladura + molienda, diagrama Tornado
#    8. Optimizador               — Curva trade-off diámetro vs costo total
#    9. Vibraciones               — PPV: modelo Holmberg-Persson
#
#  Ejecución:
#    py -m pip install streamlit plotly pandas numpy
#    py -m streamlit run mine_to_mill.py
#    → abre http://localhost:8501 en el navegador
# =============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go


# ─── CONFIGURACIÓN DE PÁGINA ─────────────────────────────────────────────────

st.set_page_config(
    page_title="Mine-to-Mill · Fragmentación",
    page_icon="⛏",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# SECCIÓN 1 — MODELOS FÍSICOS Y MATEMÁTICOS
# =============================================================================

def lilly_a(UCS, GSI, H):
    """
    Calcula el Factor de Roca de Lilly (A).

    Caracteriza la resistencia del macizo rocoso a la fragmentación.
    Combina cuatro componentes geomecánicos:
      - RMD : Rock Mass Description (descripción del macizo)
      - JPS : Joint Plane Spacing (espaciado de juntas)
      - JPO : Joint Plane Orientation = 20 (fijo, orientación promedio)
      - SGI : Specific Gravity Influence (influencia de densidad)

    Parámetros:
        UCS (float): Resistencia a compresión uniaxial (MPa)
        GSI (int)  : Geological Strength Index (10-100)
        H   (float): Altura del banco (m)

    Retorna:
        float: Factor A de Lilly (mínimo 2.0)

    Referencia:
        Lilly, P.A. (1986). AusIMM Bulletin and Proceedings, 291(3), 89-92.
    """
    RMD = 22 if GSI > 65 else 18 if GSI > 40 else 10
    JPS = 50 if GSI > 60 else 40 if GSI > 40 else 20
    SGI = min(50, UCS / 4)
    return max(2.0, 0.06 * (RMD + JPS + 20 + SGI + min(H, 15)))


def ash_mesh(d_mm):
    """
    Diseña la malla de perforación usando el Modelo de Ash.

    Relaciones empíricas:
        B = 30 × d    (d en metros)
        S = 1.15 × B
        T = 0.80 × B

    Parámetros:
        d_mm (float): Diámetro de perforación (mm)

    Retorna:
        tuple: (B, S, T) — Burden, Espaciamiento y Taco en metros

    Referencia:
        Ash, R.L. (1963). Pit and Quarry, 56(2-5).
    """
    B = 0.030 * d_mm
    return B, 1.15 * B, 0.80 * B


def kuz_ram(A, d_mm, B, S, H, T, rho_e, RWS):
    """
    Modelo Kuz-Ram para predicción de fragmentación por voladura.

    Ecuaciones:
        Q   = π·(d/2)² · L_carga · ρ_explosivo        [kg/hole]
        V   = B · S · H                                 [m³/hole]
        PF  = Q / V                                     [kg/m³]
        n   = (2.2 - 14·d/B)·√((1+S/B)/2)·(1-T/H)    [uniformidad]
        X50 = A·(V/Q)^0.8·Q^0.167·(115/RWS)^0.633     [cm]
        F80 = X50 · 2.321^(1/n)                         [cm]

    Parámetros:
        A     (float): Factor de roca de Lilly
        d_mm  (float): Diámetro de perforación (mm)
        B,S,H,T       : Parámetros de la malla (m)
        rho_e (float): Densidad del explosivo (kg/m³)
        RWS   (int)  : Relative Weight Strength (ANFO = 100)

    Retorna:
        tuple: Q (kg), V (m³), PF (kg/m³), n, X50 (cm), F80 (cm)

    Referencia:
        Cunningham, C.V.B. (1983). 1st Int. Symp. Rock Fragmentation
        by Blasting, Luleå, Sweden.
    """
    dm  = d_mm / 1000.0
    hc  = max(0.1, H - T)
    Q   = np.pi * (dm / 2) ** 2 * hc * rho_e
    V   = B * S * H
    PF  = Q / V
    nu  = float(np.clip(
        (2.2 - 14 * dm / B) * np.sqrt((1 + S / B) / 2) * (1 - T / H),
        0.5, 3.0
    ))
    X50 = A * (V / Q) ** 0.8 * Q ** 0.167 * (115 / RWS) ** 0.633
    F80 = X50 * 2.321 ** (1.0 / nu)
    return Q, V, PF, nu, X50, F80


def bond_w(Wi, F80_cm, P80_um):
    """
    3ª Ley de Bond: energía específica de molienda.

    Ecuación:
        W = 10 · Wi · (1/√P80 - 1/√F80)    [kWh/t]

    Los tamaños P80 y F80 deben estar en μm.
    Conversión: F80_μm = F80_cm × 10 000

    Parámetros:
        Wi     (float): Índice de trabajo de Bond (kWh/t)
        F80_cm (float): F80 del alimento de mina (cm)
        P80_um (float): P80 objetivo del producto (μm)

    Retorna:
        float: Energía W (kWh/t), mínimo 0

    Referencia:
        Bond, F.C. (1952). Trans. AIME, 193, 484-494.
    """
    return max(0.0, 10 * Wi * (1 / np.sqrt(P80_um) - 1 / np.sqrt(F80_cm * 1e4)))


def ppv(Q, R):
    """
    Velocidad Pico de Partícula — Modelo Holmberg-Persson.

    Ecuación:
        PPV = 1140 · (R / √Q)^(-1.6)    [mm/s]

    Parámetros:
        Q (float): Masa de explosivo por hole (kg)
        R (float): Distancia a la estructura (m)

    Retorna:
        float: PPV en mm/s

    Límites DIN 4150:
        < 25 mm/s  → seguro
        25-50 mm/s → precaución
        > 50 mm/s  → riesgo de daño
    """
    return 1140 * (max(10.0, R) / np.sqrt(max(1.0, Q))) ** -1.6


def rosin_r(X50_mm, n, pts=120):
    """
    Distribución granulométrica de Rosin-Rammler.

    Ecuación:
        P(x) = [1 - exp(-0.693 · (x/X50)^n)] × 100   [%]

    Parámetros:
        X50_mm (float): Tamaño medio de fragmento (mm)
        n      (float): Índice de uniformidad
        pts    (int)  : Número de puntos de la curva

    Retorna:
        tuple: (x_mm, P_pct) — tamaños (mm) y % pasante acumulado
    """
    lo = max(1.0, X50_mm * 0.02)
    hi = X50_mm * 12
    x  = np.geomspace(lo, hi, pts)
    P  = (1 - np.exp(-0.693 * (x / X50_mm) ** n)) * 100
    return x, P


@st.cache_data
def run_mc(A, sA, Wi, sWi, d, B, S, H, T, rho_e, RWS, P80, Ce, Cn, rhoR, N=5000):
    """
    Simulación Monte Carlo vectorizada (5 000 escenarios).

    Muestrea aleatoriamente:
        A_sim  ~ N(A,  sA²)   — variabilidad geológica del macizo
        Wi_sim ~ N(Wi, sWi²)  — variabilidad de la dureza del mineral

    Para cada escenario calcula X50, F80, W, C_vol, C_mol y C_total.
    Los resultados permiten obtener P10/P50/P90 del costo Mine-to-Mill.

    Usa @st.cache_data para no recalcular si los parámetros no cambian.

    Retorna:
        pd.DataFrame: columnas X50_mm, F80_mm, W, cv, cm, ct
    """
    rng = np.random.default_rng(42)
    As  = np.maximum(1.5, A  + sA  * rng.standard_normal(N))
    Ws  = np.maximum(1.0, Wi + sWi * rng.standard_normal(N))

    dm  = d / 1000.0
    hc  = max(0.1, H - T)
    Q_  = np.pi * (dm / 2) ** 2 * hc * rho_e
    V_  = B * S * H
    PF_ = Q_ / V_
    nu_ = float(np.clip(
        (2.2 - 14 * dm / B) * np.sqrt((1 + S / B) / 2) * (1 - T / H),
        0.5, 3.0
    ))
    X50s = As * (V_ / Q_) ** 0.8 * Q_ ** 0.167 * (115 / RWS) ** 0.633
    F80s = X50s * 2.321 ** (1.0 / nu_)
    Ws_e = np.maximum(0, 10 * Ws * (1 / np.sqrt(P80) - 1 / np.sqrt(F80s * 1e4)))

    cv = np.full(N, PF_ / rhoR * Ce)
    cm = Ws_e * Cn

    return pd.DataFrame({
        "X50_mm": X50s * 10,
        "F80_mm": F80s * 10,
        "W":      Ws_e,
        "cv":     cv,
        "cm":     cm,
        "ct":     cv + cm,
    })


def calc_opt(A, H, rhoR, Wi, P80, Ce, Cn, rho_e, RWS, factor):
    """
    Optimizador Mine-to-Mill: barre diámetros estándar (89–311 mm).

    Para cada diámetro calcula C_vol + C_mol y encuentra el mínimo.
    El diámetro óptimo balancea el costo de explosivos con el de energía
    eléctrica en planta (curva en forma de 'U').

    Retorna:
        pd.DataFrame: columnas d, C_vol, C_mol, C_total
    """
    diams = [89, 102, 115, 127, 140, 152, 165, 178, 200, 229, 251, 311]
    rows  = []
    for d_ in diams:
        B_, S_, T_ = ash_mesh(d_)
        _, _, PF_, _, _, F80_ = kuz_ram(A, d_, B_, S_, H, T_, rho_e, RWS)
        W_  = bond_w(Wi, F80_, P80)
        cv_ = PF_ / rhoR * Ce * factor
        cm_ = W_ * Cn
        rows.append({"d": d_, "C_vol": cv_, "C_mol": cm_, "C_total": cv_ + cm_})
    return pd.DataFrame(rows)


# =============================================================================
# SECCIÓN 2 — BASE DE DATOS DE EXPLOSIVOS
# =============================================================================

EXPL = {
    # Nombre             RWS    rho(kg/m³)  factor_precio
    "ANFO":             {"rws": 100, "rho": 850,  "factor": 1.00},
    "Heavy ANFO 70/30": {"rws": 118, "rho": 1150, "factor": 1.30},
    "Emulsión":         {"rws": 115, "rho": 1250, "factor": 1.60},
}


# =============================================================================
# SECCIÓN 3 — PALETA DE COLORES Y LAYOUT DE GRÁFICOS
# =============================================================================

AMBER = "#e8a000"   # voladura / curvas principales
GREEN = "#3a8a46"   # seguro / P10 optimista
RED   = "#8a3a3a"   # peligro / P90 pesimista
BLUE  = "#5060a0"   # costo molienda
DIM   = "#64584e"   # texto secundario

BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#121416",
    plot_bgcolor="#0b0c0e",
    font=dict(family="monospace", color="#d2c8bc", size=11),
    margin=dict(l=55, r=25, t=40, b=50),
    legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
)


# =============================================================================
# SECCIÓN 4 — SIDEBAR: ENTRADA DE DATOS
# =============================================================================

with st.sidebar:
    st.markdown("## ⛏ Mine-to-Mill")
    st.caption("Kuz-Ram · Bond · Monte Carlo · Lilly")
    st.divider()

    st.markdown("### Geometría de Mina")
    d     = st.number_input("Diámetro de perforación d (mm)", 75, 500, 165, step=5)
    H     = st.number_input("Altura de banco H (m)", 3.0, 30.0, 10.0, step=0.5)
    rho_r = st.number_input("Densidad de roca ρ_r (t/m³)", 1.0, 4.0, 2.7,
                             step=0.05, format="%.2f")

    st.markdown("### Macizo Rocoso")
    UCS = st.number_input("Resistencia UCS (MPa)", 10, 300, 80, step=5)
    GSI = st.slider("GSI (Geological Strength Index)", 10, 100, 55)

    st.markdown("### Explosivo")
    expl_name = st.radio("Tipo de explosivo", list(EXPL.keys()))
    E = EXPL[expl_name]
    st.info(
        f"RWS: {E['rws']} · ρ: {E['rho']/1000:.2f} g/cc · "
        f"Factor precio: ×{E['factor']:.2f}"
    )

    st.markdown("### Metalurgia de Planta")
    Wi  = st.number_input("Wi — Índice de Bond (kWh/t)", 1.0, 50.0, 14.0, step=0.5)
    sWi = st.number_input("σ(Wi) — Desviación estándar (kWh/t)", 0.1, 10.0,
                           2.0, step=0.1, format="%.1f")
    P80 = st.number_input("P₈₀ objetivo (μm)", 10, 1000, 150, step=10)
    st.caption("Típico: 75 μm (fino) · 150 μm (medio) · 250 μm (grueso)")

    st.markdown("### Economía")
    Ce = st.number_input("Precio base explosivo ($/kg)", 0.10, 5.0, 0.80,
                          step=0.05, format="%.2f")
    Cn = st.number_input("Tarifa eléctrica ($/kWh)", 0.005, 0.5, 0.060,
                          step=0.005, format="%.3f")

    st.markdown("### Monte Carlo")
    sA       = st.number_input("σ(A) — Variabilidad factor de roca", 0.1, 5.0,
                                1.5, step=0.1, format="%.1f")
    R_struct = st.number_input("Distancia a estructura (m)", 10, 2000, 150, step=10)


# =============================================================================
# SECCIÓN 5 — CÁLCULOS BASE (se actualizan automáticamente con el sidebar)
# =============================================================================

B, S, T  = ash_mesh(d)
A_val    = lilly_a(UCS, GSI, H)
Q, V, PF, nu, X50, F80 = kuz_ram(A_val, d, B, S, H, T, E["rho"], E["rws"])
X50mm    = X50 * 10
F80mm    = F80 * 10
W_base   = bond_w(Wi, F80, P80)
Ce_adj   = Ce * E["factor"]
ppv_cur  = ppv(Q, R_struct)

mc = run_mc(
    A_val, sA, Wi, sWi, d, B, S, H, T,
    E["rho"], E["rws"], P80, Ce_adj, Cn, rho_r
)
P10, P50, P90 = np.percentile(mc["ct"], [10, 50, 90])


# =============================================================================
# SECCIÓN 6 — ENCABEZADO Y BARRA DE ESTADO EN TIEMPO REAL
# =============================================================================

st.title("⛏ Mine-to-Mill · Análisis de Fragmentación por Voladura")
st.caption(
    f"Explosivo: **{expl_name}** · Motor MC: 5 000 escenarios · "
    f"Modelos: Kuz-Ram, Bond, Lilly, Holmberg-Persson"
)

ppv_icon = "🔴" if ppv_cur > 100 else "🟡" if ppv_cur > 50 else "🟢"
for col, (lbl, val) in zip(st.columns(7), [
    ("d (mm)",          str(d)),
    ("Factor A",        f"{A_val:.2f}"),
    ("X₅₀ (mm)",        f"{X50mm:.0f}"),
    ("F₈₀ (mm)",        f"{F80mm:.0f}"),
    ("W (kWh/t)",       f"{W_base:.2f}"),
    ("P50 ($/t)",       f"{P50:.4f}"),
    (f"PPV {ppv_icon}", f"{ppv_cur:.0f} mm/s"),
]):
    col.metric(lbl, val)

st.divider()


# =============================================================================
# SECCIÓN 7 — TABS DE RESULTADOS
# =============================================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔩 Diseño Malla",
    "🪨 Fragmentación",
    "🎲 Riesgo MC",
    "💰 Economía",
    "⚙️ Optimizador",
    "🔊 Vibraciones",
])


# ─── TAB 1: DISEÑO DE MALLA ──────────────────────────────────────────────────
with tab1:
    for col, (lbl, val, tip) in zip(st.columns(4), [
        ("Burden B (m)",        f"{B:.2f}",     "= 30 × d (metros)"),
        ("Espaciamiento S (m)", f"{S:.2f}",     "= 1.15 × B"),
        ("Taco T (m)",          f"{T:.2f}",     "= 0.80 × B"),
        ("Factor Lilly A",      f"{A_val:.2f}", "Alimenta el modelo Kuz-Ram"),
    ]):
        col.metric(lbl, val, help=tip)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Parámetros de Diseño")
        st.dataframe(
            pd.DataFrame({
                "Parámetro": [
                    "Longitud de carga útil",
                    "Masa explosivo / hole (Q)",
                    "Volumen roca / hole (V)",
                    "Factor potencia volumétrico",
                    "Factor potencia másico",
                    "Índice de uniformidad (n)",
                ],
                "Valor": [
                    f"{H - T:.2f} m",
                    f"{Q:.1f} kg",
                    f"{V:.1f} m³",
                    f"{PF:.3f} kg/m³",
                    f"{PF / rho_r * 1000:.1f} g/t",
                    f"{nu:.3f}",
                ],
            }),
            hide_index=True, use_container_width=True
        )

    with col_right:
        st.markdown("#### Malla de Perforación — Vista en Planta")
        cols_h, rows_h = 5, 4
        x_h = [(c + 0.5) * S for r in range(rows_h) for c in range(cols_h)]
        y_h = [(r + 0.5) * B for r in range(rows_h) for c in range(cols_h)]

        fig_mesh = go.Figure()
        fig_mesh.add_trace(go.Scatter(
            x=x_h, y=y_h, mode="markers",
            marker=dict(size=max(8, d / 9), color=AMBER, opacity=0.85,
                        line=dict(color="#7a5000", width=1)),
            name=f"Taladro ø{d} mm",
        ))
        for i in range(cols_h + 1):
            fig_mesh.add_vline(x=i * S, line_dash="dash",
                               line_color="#2a2c2e", line_width=0.8)
        for i in range(rows_h + 1):
            fig_mesh.add_hline(y=i * B, line_dash="dash",
                               line_color="#2a2c2e", line_width=0.8)
        fig_mesh.add_annotation(x=S / 2, y=-0.35, text=f"S = {S:.1f} m",
                                showarrow=False, font=dict(color=DIM, size=10))
        fig_mesh.add_annotation(x=-0.5, y=B / 2, text=f"B = {B:.1f} m",
                                showarrow=False, font=dict(color=DIM, size=10),
                                textangle=-90)
        fig_mesh.update_layout(
            **BASE_LAYOUT, height=320,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                       scaleanchor="x"),
        )
        st.plotly_chart(fig_mesh, use_container_width=True)


# ─── TAB 2: FRAGMENTACIÓN ────────────────────────────────────────────────────
with tab2:
    P300     = (1 - np.exp(-0.693 * (300 / X50mm) ** nu)) * 100
    oversize = 100 - P300

    for col, (lbl, val) in zip(st.columns(4), [
        ("X₅₀ Tamaño Medio (mm)",  f"{X50mm:.0f}"),
        ("F₈₀ Alimento Planta (mm)", f"{F80mm:.0f}"),
        ("n — Índice Uniformidad",  f"{nu:.2f}"),
        ("Sobresize > 300 mm (%)",  f"{oversize:.1f}"),
    ]):
        col.metric(lbl, val)

    x_rr, P_rr = rosin_r(X50mm, nu)
    fig_rr = go.Figure()
    fig_rr.add_trace(go.Scatter(
        x=x_rr, y=P_rr, mode="lines", name="% Pasante",
        line=dict(color=AMBER, width=2.5),
        fill="tozeroy", fillcolor="rgba(232,160,0,0.12)",
    ))
    fig_rr.add_vline(x=X50mm, line_dash="dash", line_color="#7a5000",
                     annotation_text="X₅₀", annotation_font_color="#7a5000",
                     annotation_position="top right")
    fig_rr.add_vline(x=F80mm, line_dash="dash", line_color=AMBER,
                     annotation_text="F₈₀", annotation_font_color=AMBER,
                     annotation_position="top right")
    fig_rr.add_hline(y=80, line_dash="dot", line_color=DIM,
                     annotation_text="80 %", annotation_position="right")
    fig_rr.add_hline(y=50, line_dash="dot", line_color=DIM,
                     annotation_text="50 %", annotation_position="right")
    fig_rr.update_layout(
        **BASE_LAYOUT, height=340,
        title="Curva Granulométrica — Distribución de Rosin-Rammler",
        xaxis=dict(type="log", title="Tamaño de partícula (mm)",
                   gridcolor="#1e2022"),
        yaxis=dict(title="% Pasante", range=[0, 100], gridcolor="#1e2022"),
    )
    st.plotly_chart(fig_rr, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Energía de Molienda — 3ª Ley de Bond")
        st.metric("Energía específica W", f"{W_base:.3f} kWh/t")
        st.code(
            f"W = 10 · {Wi} · (1/√{P80} − 1/√{F80 * 1e4:.0f})\n"
            f"W = {W_base:.3f} kWh/t"
        )
    with col_right:
        st.markdown("#### Interpretación Mine-to-Mill")
        if F80mm > 600:
            st.error(f"⚠ F₈₀ = {F80mm:.0f} mm: Fragmentación gruesa. "
                     "Riesgo de atascamiento en chancadora.")
        elif F80mm > 300:
            st.warning(f"◉ F₈₀ = {F80mm:.0f} mm: Fragmentación media. "
                       "Revisar capacidad de chancadora.")
        else:
            st.success(f"✓ F₈₀ = {F80mm:.0f} mm: "
                       "Fragmentación adecuada para chancadora.")
        st.caption("La energía de Bond crece agresivamente si F₈₀ aumenta. "
                   "Esa sensibilidad es el núcleo del concepto Mine-to-Mill.")


# ─── TAB 3: RIESGO MONTE CARLO ───────────────────────────────────────────────
with tab3:
    for col, (lbl, val, tip) in zip(st.columns(3), [
        ("P10 — Optimista ($/t)", f"{P10:.4f}",
         "90% de probabilidad de superar este costo"),
        ("P50 — Esperado ($/t)",  f"{P50:.4f}",
         "Mediana de 5 000 simulaciones"),
        ("P90 — Pesimista ($/t)", f"{P90:.4f}",
         "90% de seguridad de no exceder este costo"),
    ]):
        col.metric(lbl, val, help=tip)

    ct_arr  = mc["ct"].values
    counts, bins = np.histogram(ct_arr, bins=30)
    bin_mid = (bins[:-1] + bins[1:]) / 2
    bar_colors = [
        RED if b >= P90 else GREEN if b <= P10 else AMBER
        for b in bin_mid
    ]
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Bar(x=bin_mid, y=counts,
                              marker_color=bar_colors, marker_opacity=0.7,
                              showlegend=False))
    for xv, lbl, color in [
        (P10, "P10", GREEN), (P50, "P50", AMBER), (P90, "P90", RED)
    ]:
        fig_hist.add_vline(x=xv, line_dash="dash", line_color=color,
                           annotation_text=lbl, annotation_font_color=color,
                           annotation_position="top right")
    fig_hist.update_layout(
        **BASE_LAYOUT, height=300,
        title="Distribución Monte Carlo — 5 000 Escenarios",
        xaxis=dict(title="Costo Total ($/t)", gridcolor="#1e2022"),
        yaxis=dict(title="N° Escenarios", gridcolor="#1e2022"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Distribución de F₈₀")
        for pp_, lbl_ in [(10, "Optimista"), (50, "Esperado"), (90, "Pesimista")]:
            st.metric(f"P{pp_} — {lbl_}",
                      f"{np.percentile(mc['F80_mm'], pp_):.0f} mm")
    with col_right:
        st.markdown("#### Índice de Incertidumbre")
        idx_unc = (P90 - P10) / P50 * 100
        st.metric("Rango P90−P10 / P50", f"{idx_unc:.1f} %")
        if idx_unc > 40:
            st.warning("⚠ Alta incertidumbre. Aumentar muestreo geomecánico.")
        else:
            st.success("✓ Incertidumbre manejable. Diseño robusto.")


# ─── TAB 4: ECONOMÍA ─────────────────────────────────────────────────────────
with tab4:
    cv_p50 = float(np.percentile(mc["cv"], 50))
    cm_p50 = float(np.percentile(mc["cm"], 50))

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Desglose Voladura vs Molienda ($/t)")
        pcts = [10, 50, 90]
        df_econ = pd.DataFrame({
            "Percentil": [f"P{p}" for p in pcts],
            "Voladura":  [float(np.percentile(mc["cv"], p)) for p in pcts],
            "Molienda":  [float(np.percentile(mc["cm"], p)) for p in pcts],
        })
        fig_econ = go.Figure()
        fig_econ.add_trace(go.Bar(
            name="Voladura", x=df_econ["Percentil"], y=df_econ["Voladura"],
            marker_color=AMBER, marker_opacity=0.85))
        fig_econ.add_trace(go.Bar(
            name="Molienda", x=df_econ["Percentil"], y=df_econ["Molienda"],
            marker_color=BLUE, marker_opacity=0.85))
        fig_econ.update_layout(**BASE_LAYOUT, barmode="stack", height=260,
                               yaxis=dict(title="$/t", gridcolor="#1e2022"),
                               title="Desglose por Percentil")
        st.plotly_chart(fig_econ, use_container_width=True)

    with col_right:
        st.markdown("#### Diagrama Tornado — Sensibilidad")

        def _calc_total(params):
            B_, S_, T_ = ash_mesh(params["d"])
            aa = lilly_a(params["UCS"], params["GSI"], params["H"])
            _, _, pf_, _, _, f80_ = kuz_ram(
                aa, params["d"], B_, S_, params["H"], T_, E["rho"], E["rws"])
            return ((pf_ / params["rhoR"]) * params["Ce"] * E["factor"]
                    + bond_w(params["Wi"], f80_, params["P80"]) * params["Cn"])

        base_p = dict(d=d, H=H, UCS=UCS, GSI=GSI, Wi=Wi,
                      Ce=Ce, rhoR=rho_r, P80=P80, Cn=Cn)
        tornado_rows = []
        for name, key, lo_f, hi_f in [
            ("Wi — Dureza Bond",     "Wi",  0.75, 1.25),
            ("Diámetro perforación", "d",   0.80, 1.20),
            ("UCS",                  "UCS", 0.70, 1.30),
            ("GSI",                  "GSI", 0.80, 1.20),
            ("Precio explosivo",     "Ce",  0.80, 1.20),
        ]:
            lo_v = _calc_total({**base_p, key: base_p[key] * lo_f})
            hi_v = _calc_total({**base_p, key: base_p[key] * hi_f})
            tornado_rows.append({"Variable": name, "Rango": abs(hi_v - lo_v)})

        df_tor = pd.DataFrame(tornado_rows).sort_values("Rango", ascending=True)
        fig_tor = go.Figure(go.Bar(
            x=df_tor["Rango"], y=df_tor["Variable"],
            orientation="h", marker_color=AMBER, marker_opacity=0.8))
        fig_tor.update_layout(
            **BASE_LAYOUT, height=260,
            xaxis=dict(title="Rango de variación ($/t)", gridcolor="#1e2022"),
            title="Sensibilidad del Costo Total")
        st.plotly_chart(fig_tor, use_container_width=True)

    for col, (lbl, val) in zip(st.columns(4), [
        ("C. Voladura P50 ($/t)",  f"{cv_p50:.4f}"),
        ("C. Molienda P50 ($/t)",  f"{cm_p50:.4f}"),
        ("C. Total P50 ($/t)",     f"{P50:.4f}"),
        ("Ratio Molienda/Voladura", f"{cm_p50 / cv_p50:.2f}×"),
    ]):
        col.metric(lbl, val)


# ─── TAB 5: OPTIMIZADOR ──────────────────────────────────────────────────────
with tab5:
    df_opt  = calc_opt(A_val, H, rho_r, Wi, P80, Ce, Cn,
                       E["rho"], E["rws"], E["factor"])
    opt_row = df_opt.loc[df_opt["C_total"].idxmin()]

    cur_row   = df_opt[df_opt["d"] == d]
    delta_str = ""
    if not cur_row.empty and d != int(opt_row["d"]):
        diff = ((float(cur_row["C_total"].iloc[0]) - float(opt_row["C_total"]))
                / float(opt_row["C_total"]) * 100)
        delta_str = f"  |  Actual ({d} mm): +{diff:.1f}% sobre el óptimo"

    st.markdown(
        f"**Diámetro óptimo: {int(opt_row['d'])} mm** "
        f"· Costo mínimo: **{opt_row['C_total']:.4f} $/t**{delta_str}"
    )

    fig_opt = go.Figure()
    for y_col, name, color, width in [
        ("C_vol",   "Costo Voladura", AMBER,     2.0),
        ("C_mol",   "Costo Molienda", BLUE,      2.0),
        ("C_total", "Costo Total",    "#e0e0e0", 2.5),
    ]:
        fig_opt.add_trace(go.Scatter(
            x=df_opt["d"], y=df_opt[y_col], name=name,
            line=dict(color=color, width=width), mode="lines+markers"))
    fig_opt.add_vline(x=opt_row["d"], line_dash="dash", line_color=AMBER,
                      annotation_text=f"Óptimo {int(opt_row['d'])} mm",
                      annotation_font_color=AMBER)
    if d != int(opt_row["d"]):
        fig_opt.add_vline(x=d, line_dash="dot", line_color=DIM,
                          annotation_text="Actual", annotation_font_color=DIM)
    fig_opt.update_layout(
        **BASE_LAYOUT, height=360,
        title="Optimizador de Diámetro — Curva Trade-off Mine-to-Mill",
        xaxis=dict(title="Diámetro de perforación (mm)", gridcolor="#1e2022"),
        yaxis=dict(title="Costo ($/t)", gridcolor="#1e2022"))
    st.plotly_chart(fig_opt, use_container_width=True)

    df_display = df_opt.copy()
    df_display["Δ vs Óptimo"] = df_opt["C_total"].apply(
        lambda x: "— mínimo" if abs(x - opt_row["C_total"]) < 1e-6
        else f"+{(x - opt_row['C_total']) / opt_row['C_total'] * 100:.1f}%")
    st.dataframe(
        df_display.style.format(
            {"C_vol": "{:.4f}", "C_mol": "{:.4f}", "C_total": "{:.4f}"}
        ).highlight_min(subset=["C_total"], color="#191100"),
        hide_index=True, use_container_width=True,
        column_config={
            "d":           st.column_config.NumberColumn("Diám. mm", format="%d"),
            "C_vol":       st.column_config.NumberColumn("C. Voladura $/t"),
            "C_mol":       st.column_config.NumberColumn("C. Molienda $/t"),
            "C_total":     st.column_config.NumberColumn("C. Total $/t"),
            "Δ vs Óptimo": st.column_config.TextColumn("Δ vs Óptimo"),
        })


# ─── TAB 6: VIBRACIONES ──────────────────────────────────────────────────────
with tab6:
    ppv_status = (
        "⚠ PELIGRO"    if ppv_cur > 100 else
        "◉ PRECAUCIÓN" if ppv_cur > 50  else
        "✓ SEGURO"
    )
    for col, (lbl, val) in zip(st.columns(3), [
        ("PPV en estructura (mm/s)", f"{ppv_cur:.1f}"),
        ("Q explosivo / hole (kg)",  f"{Q:.1f}"),
        ("Distancia a estructura (m)", str(R_struct)),
    ]):
        col.metric(lbl, val)

    if ppv_cur > 100:
        st.error(ppv_status)
    elif ppv_cur > 50:
        st.warning(ppv_status)
    else:
        st.success(ppv_status)

    Rs   = np.linspace(30, 600, 150)
    PPVs = [ppv(Q, r) for r in Rs]
    fig_ppv = go.Figure()
    fig_ppv.add_trace(go.Scatter(
        x=Rs, y=PPVs, mode="lines", name="PPV",
        line=dict(color=AMBER, width=2.5),
        fill="tozeroy", fillcolor="rgba(232,160,0,0.10)"))
    for y_lim, lbl, color in [
        (25, "25 mm/s", GREEN), (50, "50 mm/s", AMBER), (100, "100 mm/s", RED)
    ]:
        fig_ppv.add_hline(y=y_lim, line_dash="dash", line_color=color,
                          annotation_text=lbl, annotation_font_color=color,
                          annotation_position="right")
    ppv_lc = RED if ppv_cur > 100 else AMBER if ppv_cur > 50 else GREEN
    fig_ppv.add_vline(x=R_struct, line_dash="dot", line_color=ppv_lc,
                      annotation_text=f"Estructura {ppv_cur:.0f} mm/s",
                      annotation_font_color=ppv_lc)
    fig_ppv.update_layout(
        **BASE_LAYOUT, height=340,
        title="PPV vs Distancia — Holmberg-Persson: PPV = 1140·(R/√Q)^(−1.6)",
        xaxis=dict(title="Distancia (m)", gridcolor="#1e2022"),
        yaxis=dict(title="PPV (mm/s)", gridcolor="#1e2022"))
    st.plotly_chart(fig_ppv, use_container_width=True)

    st.markdown("#### Límites Referenciales (DIN 4150)")
    st.dataframe(
        pd.DataFrame({
            "Límite":    ["< 25 mm/s", "25–50 mm/s", "> 50 mm/s", "> 100 mm/s"],
            "Categoría": ["Estructuras civiles", "Estructuras sensibles",
                          "Riesgo de daño", "Daño estructural severo"],
            "Estado":    ["✓ SEGURO", "◉ PRECAUCIÓN", "⚠ RIESGO", "⚠⚠ PELIGRO"],
        }),
        hide_index=True, use_container_width=True
    )
