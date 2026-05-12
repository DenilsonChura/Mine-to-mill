## Curso

**Introducción a las Aplicaciones Digitales en Minería**
Universidad · Ingeniería de Minas · 2026

Docente:Ing. APAZA CHINO JULIAN  

Alumno: CHURA QUISPE JHON DENILSON

# Mine-to-Mill · Análisis de Fragmentación por Voladura

Aplicativo web interactivo para optimizar el proceso **Mine-to-Mill**, integrando modelos de diseño de voladura, fragmentación de roca y energía de molienda bajo un enfoque probabilístico de análisis de riesgo.

\---

## Descripción del Proyecto

El concepto **Mine-to-Mill** busca optimizar la cadena de valor minera tratando la mina y la planta como un sistema integrado. Una fragmentación más fina en la voladura reduce el consumo de energía en molienda, pero incrementa el costo de explosivos. Este aplicativo encuentra el punto óptimo de ese balance.

\---

## Módulos Implementados

|#|Módulo|Modelo utilizado|
|-|-|-|
|1|Entrada de datos|Geometría, geomecánica, planta, economía|
|2|Diseño de malla|Modelo de Ash (Burden, Espaciamiento, Taco)|
|3|Factor de roca|Índice de Lilly|
|4|Fragmentación|Modelo Kuz-Ram + curva Rosin-Rammler|
|5|Energía de molienda|3ª Ley de Bond|
|6|Riesgo probabilístico|Simulación Monte Carlo (5 000 escenarios)|
|7|Análisis económico|Costo voladura + molienda, diagrama Tornado|
|8|Optimizador|Curva trade-off diámetro vs costo total|
|9|Vibraciones|Modelo Holmberg-Persson (PPV)|

\---

## Modelos Matemáticos

### Índice de Lilly

```
A = 0.06 × (RMD + JPS + JPO + SGI + H)
```

### Modelo Kuz-Ram

```
X₅₀ = A · (V/Q)^0.8 · Q^0.167 · (115/RWS)^0.633   \[cm]
F₈₀ = X₅₀ · 2.321^(1/n)                             \[cm]
```

### 3ª Ley de Bond

```
W = 10 · Wi · (1/√P₈₀ - 1/√F₈₀)                    \[kWh/t]
```

### Monte Carlo

```
A\_sim  \~ N(μ\_A,  σ\_A²)
Wi\_sim \~ N(μ\_Wi, σ\_Wi²)
C\_total = C\_voladura + C\_molienda
```

### Holmberg-Persson (PPV)

```
PPV = 1140 · (R / √Q)^(-1.6)                        \[mm/s]
```

\---

## Instalación y Ejecución

### 1\. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/mine-to-mill.git
cd mine-to-mill
```

### 2\. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3\. Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación se abre automáticamente en `http://localhost:8501`

\---

## Parámetros de Entrada

|Parámetro|Símbolo|Unidad|Valor típico|
|-|-|-|-|
|Diámetro de perforación|d|mm|89 – 311|
|Altura de banco|H|m|6 – 15|
|Densidad de roca|ρ\_r|t/m³|2.5 – 3.2|
|Resistencia uniaxial|UCS|MPa|40 – 200|
|Índice de resistencia|GSI|—|20 – 90|
|Índice de Bond|Wi|kWh/t|8 – 25|
|Objetivo de molienda|P₈₀|μm|75 – 250|
|Precio explosivo|Ce|$/kg|0.5 – 2.0|
|Tarifa eléctrica|Cn|$/kWh|0.04 – 0.12|

\---

## Estructura del Repositorio

```
mine-to-mill/
│
├── app.py              ← Aplicación principal (Streamlit)
├── requirements.txt    ← Dependencias Python
└── README.md           ← Este archivo
```

\---

## Tecnologías Utilizadas

* **Python 3.9+**
* **Streamlit** — framework de aplicaciones web
* **Plotly** — gráficos interactivos
* **NumPy** — cálculo científico y simulación Monte Carlo
* **Pandas** — manejo de datos tabulares

\---

## Referencias Bibliográficas

* Ash, R.L. (1963). *The mechanics of rock breakage*. Pit and Quarry, 56(2-5).
* Lilly, P.A. (1986). *An empirical method of assessing rock mass blastability*. AusIMM Bulletin, 291(3), 89-92.
* Cunningham, C.V.B. (1983). *The Kuz-Ram model for prediction of fragmentation from blasting*. 1st Int. Symp. on Rock Fragmentation by Blasting, Luleå, Sweden.
* Bond, F.C. (1952). *The third theory of comminution*. Trans. AIME, 193, 484-494.
* Holmberg, R. \& Persson, P.A. (1979). *Design of tunnel perimeter blasthole patterns*. Proc. Tunnelling '79, London.

\---

## 

