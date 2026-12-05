"""Spanish texts of the slides: a translation of slides_text_en.py with exactly the same keys.

The figures are shared with the English deck, so their labels stay in English.
"""
from __future__ import annotations

from typing import Any


def texts(n: dict[str, str]) -> dict[str, dict[str, Any]]:
    return {
        "common": {
            "footer_left": "EST-8515 · Proyecto Final 1 · Neural Minds",
            "footer_right": "UASD · Maestría en Ciencia de Datos e Inteligencia Artificial",
        },
        "cover": {
            "kicker": "PROYECTO FINAL 1",
            "title": "Cadenas de Markov",
            "course": "Introducción a las Distribuciones de Probabilidades para Ciencia de Datos e IA",
            "project": "en el mercado laboral de EE. UU.",
            "story": "APRENDER · ROMPER · RECUPERAR",
            "group": "Grupo Neural Minds (#5)",
            "teacher": "Profesor: Ing. Rubén Darío Estrella",
            "members_header": ("Integrante", "Matrícula"),
            "date": "Santo Domingo, D. N. — diciembre de 2026",
            "panel_caption": "P, años normales 1990–2019\n(fila: este mes · columna: próximo mes)",
            "notes": """
Buenas noches. Somos el grupo Neural Minds, número 5. Nuestro proyecto es "Cadenas de Markov en el mercado
laboral de EE. UU.". Usamos datos oficiales del gobierno para modelar cómo se mueven las personas entre tres
estados: empleado, desempleado y fuera de la fuerza laboral. En 15 minutos explicamos la teoría y luego
mostramos la demo en vivo en Python.""",
        },
        "story": {
            "title": "Una pregunta, tres respuestas",
            "takeaway": "Si conocemos las probabilidades mensuales de pasar entre E, U y N, ¿qué tan bien "
                        "describimos el mercado laboral?",
            "tag": "Resumen",
            "tiles": [
                ("APRENDER · 1990–2019", n["RModelRateNormal"], "desempleo de largo plazo del modelo",
                 f"realidad: {n['RRealRateNormal']}"),
                ("ROMPER · abril 2020", n["RAprilForecast"], "pronóstico del modelo",
                 f"realidad: {n['RAprilActual']}"),
                ("RECUPERAR · 2022–2026", n["RModelRateRecovery"], "desempleo de largo plazo del modelo",
                 f"realidad: {n['RRealRateRecovery']}"),
            ],
            "punchline": "Una simple matriz de 3 × 3 funciona muy bien en tiempos normales, y falla justo "
                         "cuando cambian las reglas.",
            "notes": f"""
Esta es toda nuestra historia en tres números. Primero APRENDEMOS: con las reglas de 1990 a 2019 el modelo
predice {n['RModelRateNormal']} de desempleo a largo plazo, y la realidad fue {n['RRealRateNormal']}. Luego la COVID ROMPE el
modelo: predijo {n['RAprilForecast']} para abril de 2020, pero la tasa real fue {n['RAprilActual']}. Al final el mercado se
RECUPERA con reglas nuevas: {n['RModelRateRecovery']} frente a {n['RRealRateRecovery']}. El resto de la charla explica cómo
obtuvimos estos números y los 20 temas que hay detrás.""",
        },
        "coverage": {
            "title": "Los 20 temas: dónde encontrarlos",
            "takeaway": "Cinco bloques de la asignación, cada uno mostrado con los datos del mercado laboral",
            "tag": "Mapa",
            "header": ("Bloque", "Temas", "Qué mostramos con el mercado laboral", "Diapositivas"),
            "blocks": [
                ("I. Fundamentos de variables aleatorias",
                 "X_t, FMP, E[Y] vs media muestral, prima justa del seguro, Var y σ"),
                ("II. Multivariadas, transformaciones, tipos",
                 "Tabla conjunta, χ² y Cov = 0 ≠ independencia, Jensen, Geométrica vs Exponencial, FDA"),
                ("III. Asintótica y aleatoriedad",
                 "PCG64 + semilla, transformada inversa, LGN sin compensación, TLC, error ~ 1/√n"),
                ("IV. Álgebra lineal", "Vector fila π, P cuadrada y Pᵗ, producto a mano, verificaciones estocásticas"),
                ("V. Cadenas de Markov y estacionariedad",
                 "P por período, π(t) = π(0)Pᵗ, regularidad, π único desde cualquier inicio"),
            ],
            "footnote": "Cada tema también está en el artículo (Sec. II, Tabla I) y en el cuaderno (una sección por tema).",
            "notes": """
Este mapa muestra los cinco bloques de la asignación y los veinte temas. Para cada bloque decimos qué mostramos
con los datos del mercado laboral y en qué diapositivas. Los mismos veinte temas se desarrollan en la Sección 2
del artículo, y el cuaderno tiene una sección por tema, así que se puede seguir cada tema desde la teoría hasta
el código y el resultado.""",
        },
        "data": {
            "title": "Los datos: quién se mueve a dónde, cada mes",
            "takeaway": "Flujos oficiales de la fuerza laboral del Bureau of Labor Statistics, publicados en FRED",
            "tag": "Datos",
            "bullets": [
                "Fuente: encuesta CPS del BLS, publicada en FRED",
                "Cada adulto está en uno de tres estados cada mes",
                "Flujos: miles de personas que pasaron del estado i al j en un mes",
                f"{n['RDataFirst']} – {n['RDataLast']}",
                "  los meses vacíos se omiten, nunca se rellenan",
                "Copia guardada → la demo también funciona sin internet",
            ],
            "states": ["Empleado", "Desempleado (buscando)", "Fuera de la fuerza laboral"],
            "kpis": [
                ("Hogares", "≈60,000", "entrevistados por mes"),
                ("Series de flujos", "9", "una por movimiento i → j"),
                ("Meses vacíos", n["RMonthsSkippedTotal"], "omitidos (cierre de 2025)"),
            ],
            "formula": "P[i, j] = flujo i → j ÷ todos los que empezaron en i",
            "notes": f"""
Nuestros datos vienen del Bureau of Labor Statistics. Cada mes entrevistan a unos sesenta mil hogares. Como
entrevistan a las mismas personas en meses seguidos, el BLS puede contar cuántas pasaron de un estado a otro.
Estas nueve series de "flujos" son nuestra materia prima. Tenemos datos de {n['RDataFirst']} a {n['RDataLast']}.
Tres meses están vacíos, sobre todo por el cierre del gobierno en 2025, y los omitimos. Para obtener
probabilidades, dividimos cada conteo entre el total de su fila.""",
        },
        "rv": {
            "title": "Un adulto al azar es una variable aleatoria",
            "takeaway": "El estado laboral de un adulto al azar es una variable aleatoria finita con su FMP",
            "tag": "Temas 1–2",
            "pmf_caption": f"FMP con datos reales · {n['RPmfMonth']}",
            "bullets": [
                "X_t = estado laboral de un adulto al azar en el mes t",
                "FMP con datos reales: valores ≥ 0 que suman 1",
                "Números a partir de X_t: indicador, ingreso, duración",
            ],
            "notes": """
Tema 1: una variable aleatoria asigna un valor a cada resultado de un experimento. Nuestro experimento es
"elegir un adulto al azar"; el valor es su estado laboral. Tema 2: la función de masa de probabilidad da la
probabilidad de cada valor. Con los datos reales, la mayoría de los adultos está empleada, una parte pequeña
está desempleada y cerca del 38 por ciento está fuera de la fuerza laboral. Las probabilidades no son
negativas y suman uno.""",
        },
        "expectation": {
            "title": "Esperanza, un juego justo y dispersión",
            "takeaway": "El seguro de desempleo como apuesta: la prima justa hace cero la ganancia esperada",
            "tag": "Temas 3–4",
            "bullets": [
                "Ingreso Y = g(X): E $5,000 · U $2,000 · N $0 (ilustrativo)",
                f"E[Y] = {n['RIncomeE']}, σ = {n['RIncomeSigma']}",
                f"3b: media muestral {n['RIncomeSample']} · Z = {n['RZIncome']}, p = {n['RZIncomeP']} → no se rechaza H₀",
                "3a: pagas c al mes y recibes B si pierdes el empleo el próximo mes",
                "Bernoulli 1{X = U}: Var = p(1 − p)",
            ],
            "gain": "E[ganancia] = q·B − c = 0",
            "kpi_label": "Prima mensual justa c*",
            "kpi_caption": "el precio que hace justa la apuesta",
            "kpis": [
                ("q = P(E→U)", n["RQJobLoss"], "pérdida de empleo"),
                ("B", n["RPayout"], "beneficios esperados"),
                ("E[Y]", n["RIncomeE"], "ingreso mensual"),
            ],
            "edge": "Cobrar más que c* → la aseguradora tiene una ventaja esperada positiva, como la "
                    "ventaja de un casino.",
            "notes": f"""
Tema 3: la esperanza es el promedio a largo plazo. Con nuestros ingresos ilustrativos, el ingreso mensual
esperado es {n['RIncomeE']}. 3b: al simular 100,000 adultos, la media muestral es {n['RIncomeSample']}. ¿Es distinta de la
esperanza? La prueba Z de la clase: H0 dice que mu es igual a E de Y; Z vale {n['RZIncome']}, dentro de más o menos
{n['RZCritTwo']}, valor p {n['RZIncomeP']}, así que no rechazamos H0: la diferencia es error de muestreo. 3a: vemos el seguro de desempleo como una apuesta. Un trabajador pierde el empleo el
próximo mes con probabilidad {n['RQJobLoss']}. Si el beneficio es {n['RPayout']}, la prima justa es q por B,
{n['RFairPremium']} al mes. Tema 4: la varianza y la desviación estándar miden la dispersión; el coeficiente de variación del ingreso es
{n['RIncomeCV']}.""",
        },
        "joint": {
            "title": "Este mes y el próximo NO son independientes",
            "takeaway": "Esta dependencia es justo la información que usa una cadena de Markov",
            "tag": "Temas 5–6",
            "kpis": [
                ("χ² (n = 1,000)", n["RChiSq"], f"crítico {n['RChiCritical']} (gl {n['RChiDof']})"),
                ("V de Cramér", n["RCramersV"], "dependencia fuerte"),
                ("Celda (U, U)", f"{n['RIndepGap']}×", "vs independencia"),
            ],
            "bullets": [
                f"Bayes: de los que están en U, {n['RBayesE']} eran E el mes anterior",
                "Independientes ⇔ conjunta = producto de marginales",
            ],
            "cov_title": "Cov = 0 no implica independencia",
            "cov_text": "D ∈ {−1, 0, 1} y S = D²: Cov(D, S) = 0, pero S depende totalmente de D.",
            "notes": f"""
Tema 5: la distribución conjunta de este mes y el próximo sale de la tabla de flujos. El teorema de Bayes la lee
al revés: de las personas desempleadas este mes, {n['RBayesE']} estaban empleadas el mes anterior, {n['RBayesU']} ya
estaban desempleadas y {n['RBayesN']} estaban fuera de la fuerza laboral. Tema 6: si los dos meses fueran
independientes, la tabla conjunta sería igual al producto de sus marginales. No lo es. La probabilidad de estar
desempleado dos meses seguidos es unas 13 veces mayor de lo que predice la independencia. La prueba chi-cuadrado
en cuatro pasos: H0 es la independencia; chi-cuadrado vale {n['RChiSq']}; el valor crítico con {n['RChiDof']} grados de
libertad es {n['RChiCritical']}; rechazamos H0. Y una advertencia: covarianza cero no significa
independencia. Si D vale -1, 0 o 1 y S es D al cuadrado, su covarianza es cero, pero S depende totalmente de D.""",
        },
        "jensen": {
            "title": "Función de una variable aleatoria: Jensen",
            "takeaway": "Nunca pongas el promedio dentro de una función no lineal",
            "tag": "Tema 7",
            "g": "g(T) = $2,000 × min(T, tope)",
            "kpis": [
                ("E[g(T)]", n["RJensenEG"], "costo esperado real"),
                ("g(E[T])", n["RJensenGE"], "con el promedio"),
                ("De más", n["RJensenGap"], "tope = 6 meses"),
            ],
            "bullets": [
                "g se dobla (cóncava) ⇒ E[g(T)] ≤ g(E[T])",
                "Topes cortos: gran diferencia · topes largos: casi nunca se alcanzan",
            ],
            "notes": f"""
El Tema 7 trata de funciones de variables aleatorias. Los beneficios de desempleo terminan después de un
número máximo de meses, así que el beneficio total es 2,000 dólares por el mínimo entre la duración y el tope.
Esta función se dobla, así que el promedio de g es menor que g del promedio. Con un tope de 6 meses el costo
esperado real es {n['RJensenEG']}, pero si ponemos la duración promedio dentro de g obtenemos {n['RJensenGE']}. En la
demo movemos el tope con un control deslizante.""",
        },
        "durations": {
            "title": "¿Cuánto dura el desempleo?",
            "takeaway": "Geométrica en meses enteros, Exponencial en tiempo continuo: la misma ley, redondeada",
            "tag": "Temas 8–9",
            "kpis": [
                ("Salida p", n["RExitP"], "por mes"),
                ("E[T] = 1/p", n["RETMonths"], "meses"),
                ("λ", n["RExpRate"], "tasa exponencial"),
            ],
            "bullets": [
                f"Discreta: T ~ Geométrica(p) · prueba Z de 1/p: p = {n['RZDurationP']}",
                "Continua: Exponencial(λ), igual P(T > k) en meses enteros",
            ],
            "real_title": f"Realidad: {n['RUempmean']} semanas vs modelo {n['RETWeeks']}",
            "real_text": "El modelo no tiene memoria; en la realidad, encontrar empleo es más difícil con el tiempo.",
            "notes": f"""
Tema 8: cada mes una persona desempleada sale del desempleo con probabilidad {n['RExitP']}. El número de meses
es Geométrico, con media uno entre p, unos {n['RETMonths']} meses; la prueba Z no rechaza esta media (valor p
{n['RZDurationP']}). Con la ley Binomial, de {n['RLosersWorkers']} trabajadores, la probabilidad de que {n['RLosersAtLeast']} o más
pierdan el empleo el próximo mes es {n['RLosersBinom']}; Poisson da {n['RLosersPoisson']} y la aproximación Normal
{n['RLosersNormal']}. Tema 9: si medimos el tiempo exacto, obtenemos la
distribución Exponencial, su versión continua; en meses enteros ambas dan la misma probabilidad de seguir
desempleado. Pero el promedio real es {n['RUempmean']} semanas, mucho más largo: el modelo de Markov no tiene memoria
y, en la realidad, la probabilidad de encontrar empleo baja cuanto más se espera.""",
        },
        "cdf": {
            "title": "La FDA: F(x) = P(X ≤ x)",
            "takeaway": "Una escalera para variables discretas, una curva suave para continuas; ambas van de 0 a 1",
            "tag": "Tema 10",
            "formulas": [
                ("F(x) = P(X ≤ x)", 16),
                ("F(k) = 1 − (1 − p)ᵏ", 16),
                (f"F(x) = 1 − e^(−λx), λ = {n['RExpRate']}", 13),
            ],
            "notes": """
Tema 10: la función de distribución acumulada da la probabilidad de un valor menor o igual que x. A la
izquierda, el ingreso mensual es discreto, así que su FDA es una escalera: salta en 0, 2,000 y 5,000 dólares
según la probabilidad de cada estado. A la derecha, la duración del desempleo: la FDA Geométrica es una
escalera, la FDA Exponencial es una curva suave, y se tocan en cada mes entero. La FDA de 20,000 personas
simuladas queda sobre la teoría. Toda FDA va de 0 a 1 y nunca baja.""",
        },
        "randomness": {
            "title": "Cómo crea aleatoriedad la computadora",
            "takeaway": "Misma semilla, mismos números: cada resultado de esta charla se puede repetir exactamente",
            "tag": "Tema 13",
            "kpis": [
                ("Generador", "PCG64", "NumPy, pseudoaleatorio"),
                ("Semilla", n["RSeed"], "fija en cada ejecución"),
            ],
            "rule": "Transformada inversa: sorteamos u ~ U(0, 1) y tomamos el\nprimer estado con probabilidad acumulada > u",
            "from_u": "Desde U, el próximo mes:",
            "example": "Ejemplo: u = 0.62 cae en el bloque U → la persona sigue desempleada el próximo mes.",
            "notes": f"""
Tema 13: las computadoras crean números pseudoaleatorios con una fórmula. Usamos el generador PCG64 con semilla
{n['RSeed']}. Misma semilla, mismos números, así que cualquiera puede repetir nuestros resultados; el cuaderno lo
verifica. Para simular el próximo mes usamos el muestreo por transformada inversa: desde U, las probabilidades
acumuladas dividen la recta de 0 a 1 en tres bloques. Sorteamos un número uniforme u y vemos en qué bloque cae.""",
        },
        "lln": {
            "title": "Ley de los Grandes Números, sin 'compensación'",
            "takeaway": "Los promedios se estabilizan por dilución, no porque la mala suerte se compense",
            "tag": "Tema 12",
            "share": f"Una persona, 200,000 meses: proporción en U = {n['RLLNShare']} → π_U = {n['RPiUNormal']}",
            "streaks": f"Tras 1, 3 o 5 meses en U, siguen {n['RStayA']}, {n['RStayC']}, {n['RStayE']} "
                       f"· prueba Z: todos los p ≥ {n['RStreakPMin']}",
            "notes": f"""
Tema 12: la Ley de los Grandes Números dice que el promedio muestral se acerca al valor esperado. Una persona
simulada, seguida durante 200,000 meses, pasa casi exactamente la proporción estacionaria del tiempo en
desempleo. Pero la ley NO dice que la mala suerte deba compensarse pronto; esa es la falacia del jugador. A la
derecha: después de 1, 3 o 5 meses seguidos en desempleo, la probabilidad de seguir desempleado es la misma: la prueba
Z para una proporción nunca rechaza H0 de que es igual a P de U a U (todos los valores p son al menos
{n['RStreakPMin']}). Las rachas viejas no se corrigen; solo se diluyen entre muchos meses nuevos.""",
        },
        "clt": {
            "title": "Límite central y error de Monte Carlo",
            "takeaway": "Asimétrico para una persona, Normal para muchas: la dispersión baja como σ/√n",
            "tag": "Tema 11",
            "kpis": [
                ("Dispersión, n = 1", n["RCLTStdA"], "una persona"),
                ("n = 10", n["RCLTStdB"], "diez personas"),
                ("n = 100", n["RCLTStdC"], "cien personas"),
            ],
            "mc": f"Error de Monte Carlo {n['RMCRmseFirst']} → {n['RMCRmseLast']} cuando n crece ×256 (√256 = 16)",
            "notes": f"""
Tema 11: el Teorema del Límite Central. La proporción de meses en desempleo de una persona es muy asimétrica:
la mayoría nunca está desempleada en un año. Pero el promedio de muchas personas se ve Normal, y su dispersión
baja como sigma entre la raíz de n. Como es Normal, se aplica el intervalo chi-cuadrado de la clase: el
intervalo del 95% para sigma con n = 100 va de {n['RCLTSigmaLow']} a {n['RCLTSigmaHigh']} y contiene el valor teórico
{n['RCLTSigmaTheory']}. El error estándar de una proporción Binomial controla nuestro error de Monte Carlo: para reducir el error
a la mitad necesitamos 4 veces más personas simuladas. El gráfico log-log muestra el error medido sobre la
línea teórica.""",
        },
        "linear_algebra": {
            "title": "Álgebra lineal: vectores, matrices, productos",
            "takeaway": "Una distribución es un vector fila; las reglas son una matriz estocástica",
            "tag": "Temas 14–17",
            "bullets": [
                "Distribución = vector fila π = [π_E, π_U, π_N]",
                "Reglas = matriz cuadrada P de 3 × 3; P⁰ = I; Pᵗ = movimientos en t meses",
                "Producto de matrices programado a mano con 3 ciclos",
                "Vector de probabilidad: πᵢ ≥ 0, Σ πᵢ = 1",
                "Matriz estocástica: cada fila es un vector de probabilidad",
            ],
            "table_header": ("P normal", "→ E", "→ U", "→ N"),
            "from": "desde",
            "kpis": [
                ("A mano vs NumPy", n["RMatmulDiff"], "solo redondeo"),
                ("Suma de filas", "= 1", "verificada con tolerancia 1e-9"),
            ],
            "notes": f"""
Temas 14 a 17. Escribimos la distribución como un vector fila y las reglas como una matriz cuadrada. Las
potencias de P dan las probabilidades de moverse en t meses, y P a la cero es la identidad. Programamos la
multiplicación de matrices a mano con tres ciclos y la comparamos con NumPy: la diferencia es de unos
{n['RMatmulDiff']}, solo redondeo. Cada función verifica que los vectores sean de probabilidad y que las matrices
sean estocásticas, no negativas y con filas que suman uno, siempre con una pequeña tolerancia.""",
        },
        "transition": {
            "title": "Matriz de transición P de cada período",
            "takeaway": "La mayoría se queda donde está; el desempleo es corto",
            "tag": "Tema 18",
            "mle": "Probabilidad condicional: P(j | i) = nᵢⱼ / nᵢ",
            "notes": f"""
Tema 18: la matriz de transición. Sumamos los flujos mensuales de cada período y dividimos cada fila entre su
total. Cada entrada es una probabilidad condicional de la tabla de contingencia, la probabilidad de j dado i
(también es el estimador de máxima verosimilitud). En los años normales, {n['RPNormalEE']} de los empleados siguen
empleados; solo {n['RPNormalUU']} de los desempleados siguen desempleados: el desempleo es corto. Durante la COVID
subió la pérdida de empleo; en la recuperación, la pérdida de empleo es la más baja de los tres períodos.""",
        },
        "learn": {
            "title": "APRENDER: todo inicio llega al mismo π",
            "takeaway": "Una cadena regular olvida dónde empezó; el modelo aprendió las reglas normales",
            "tag": "Temas 19–20",
            "kpis": [
                ("Modelo, largo plazo", n["RModelRateNormal"], "tasa de desempleo"),
                ("Realidad", n["RRealRateNormal"], "promedio 1990–2019"),
            ],
            "bullets": [
                f"Regular: P^k > 0 con k = {n['RRegularKNormal']} ⇒ un único π estacionario",
                "Resuelto de 2 formas (vector propio, sistema lineal): misma respuesta",
                f"|λ₂| = {n['RLambdaNormal']}: a menos de 1% tras {n['RMixNormal']} meses",
            ],
            "notes": f"""
Temas 19 y 20. La distribución avanza con pi de t igual a pi de cero por P a la t. Nuestra matriz es regular,
así que hay exactamente una distribución estacionaria, y todo inicio converge a ella: todos empleados, todos
desempleados o partes iguales; todos terminan en el mismo lugar. Resolvimos pi P igual a pi de dos formas y
obtuvimos la misma respuesta. El segundo valor propio, {n['RLambdaNormal']}, fija la velocidad. La tasa de desempleo de
largo plazo es {n['RModelRateNormal']}, y el promedio real fue {n['RRealRateNormal']}. El modelo aprendió las reglas normales.""",
        },
        "break": {
            "title": "ROMPER: la COVID cambió las reglas",
            "takeaway": "El modelo no se equivocó sobre las reglas viejas: las reglas cambiaron",
            "tag": "Tema 19",
            "kpis": [
                ("Pronóstico", n["RAprilForecast"], "abril 2020"),
                ("Realidad", n["RAprilActual"], "abril 2020"),
                ("Pico P(E→U)", n["RPeakEU"], "mensual"),
            ],
            "homogeneity": "Una sola P para todos los meses (homogeneidad): la COVID la rompió",
            "notes": f"""
Ahora ROMPEMOS el modelo. Partimos de la situación real de febrero de 2020 y pronosticamos con las reglas
normales. El pronóstico para abril de 2020 es {n['RAprilForecast']}; la realidad fue {n['RAprilActual']}. Una prueba Z
de cola derecha para una proporción, con una encuesta de {n['RCovidN']} personas, da Z de unos {n['RCovidZ']}, muy por encima
de {n['RZCritRight']}: rechazamos las reglas normales. El modelo no se equivoca sobre las reglas viejas: las reglas cambiaron. A la derecha, la probabilidad mensual de perder el
empleo: plana durante 30 años y luego un salto a {n['RPeakEU']} en abril de 2020. Una cadena de Markov con una sola
matriz supone que esta línea es plana.""",
        },
        "recover": {
            "title": "RECUPERAR: reglas nuevas después de 2022",
            "takeaway": "Un período nuevo necesita una matriz nueva; entonces el modelo vuelve a funcionar",
            "tag": "Tema 20",
            "kpis": [
                ("Modelo, largo plazo", n["RModelRateRecovery"], "tasa de desempleo"),
                ("Realidad", n["RRealRateRecovery"], "promedio 2022–2026"),
            ],
            "kpis_more": [
                ("P(E→U)", n["RPRecoveryEU"], "la menor de 3 períodos"),
                ("Proporción en N", n["RPiRecoveryN"], f"vs {n['RPiNormalN']} antes de 2020"),
            ],
            "lesson": "Cuando las reglas cambian, hay que estimar una matriz nueva.",
            "notes": f"""
Al final el mercado se RECUPERA. Con la matriz de 2022 a hoy, la tasa de desempleo de largo plazo es
{n['RModelRateRecovery']}, muy cerca del valor real de {n['RRealRateRecovery']}. La pérdida de empleo es ahora la más baja de
los tres períodos. La proporción de personas fuera de la fuerza laboral es mayor que antes de 2020, lo que
concuerda con una población más envejecida. Lección: cuando las reglas cambian, hay que estimar una matriz nueva.""",
        },
        "sensitivity": {
            "title": "Sensibilidad y limitaciones",
            "takeaway": "Pequeños cambios en la pérdida de empleo mueven mucho el desempleo de largo plazo",
            "tag": "Límites",
            "kpis": [
                (f"P(E→U) {n['RSensLowFactor']}", n["RSensLow"], "tasa de largo plazo"),
                ("Base", n["RSensBase"], "tasa de largo plazo"),
                (f"P(E→U) {n['RSensHighFactor']}", n["RSensHigh"], "tasa de largo plazo"),
            ],
            "limits_title": "Limitaciones",
            "limits": [
                "Sin memoria: encontrar empleo es más difícil con el tiempo",
                "Una P por período: no ve choques repentinos",
                "Una sola cadena para todos (edad y educación difieren)",
                "Errores de la encuesta crean movimientos falsos (U ↔ N)",
                "Ingresos y tope de beneficios son valores ilustrativos",
            ],
            "notes": f"""
Sensibilidad: si la probabilidad de perder el empleo sube un 20 por ciento, el desempleo de largo plazo pasa de
{n['RSensBase']} a {n['RSensHigh']}. Pequeños cambios en la pérdida de empleo importan mucho. Limitaciones: la cadena no
tiene memoria, una matriz por período no ve los choques, todos comparten una sola matriz, la encuesta tiene
errores de medición y nuestros ingresos son ilustrativos. Ahí es donde empezaría un modelo mejor.""",
        },
        "conclusions": {
            "title": "Conclusiones y vínculos con la IA",
            "takeaway": "Simple, exacto, verificable, y honesto sobre cuándo se rompe",
            "tag": "Conclusiones",
            "cards": [
                ("Qué funciona", [
                    "Una cadena de 3 × 3 reproduce el desempleo de largo plazo en tiempos estables",
                    "P regular ⇒ π único; velocidad = |λ₂|",
                    "La simulación confirma cada resultado matricial",
                ]),
                ("Dónde se rompe", [
                    "Los choques rompen la homogeneidad en el tiempo",
                    "Sin memoria: episodios demasiado cortos",
                    "Solución: reglas por período, estados de duración",
                ]),
                ("Vínculos con la IA", [
                    "Modelos ocultos de Markov y n-gramas",
                    "Cambio de distribución (COVID)",
                    "PageRank, MCMC, tiempo de mezcla",
                    "Aprendizaje por refuerzo (MDP)",
                ]),
            ],
            "message": "Un modelo entrenado con el pasado solo es tan bueno como las reglas que aprendió.",
            "notes": """
Para concluir: una simple cadena de Markov de tres estados describe muy bien el mercado laboral en tiempos
estables, y el álgebra lineal nos dice por qué y qué tan rápido converge. Nuestras simulaciones confirman la
teoría. El modelo se rompe cuando cambian las reglas, lo que en IA llamamos cambio de distribución. Las mismas
herramientas aparecen en los modelos ocultos de Markov, los modelos de lenguaje, PageRank, MCMC, el aprendizaje
por refuerzo y el riesgo de crédito.""",
        },
        "demo": {
            "title": "Demo en vivo",
            "takeaway": "Cada gráfico y número de estas diapositivas fue producido por el mismo programa",
            "tag": "Demo",
            "open": "Abrir en Google Colab → Entorno de ejecución → Ejecutar todas",
            "kpis": [
                ("Verificaciones", n["RChecksPassed"], "reproducibles"),
                ("Pruebas", "213", "automáticas (pytest)"),
                ("Controles", "5", "período, mes, inicio, n, semilla"),
            ],
            "repo_label": "Código y datos",
            "repo_caption": "código abierto",
            "thanks": "Gracias. ¿Preguntas?",
            "notes": """
Ahora pasamos a la demo en vivo en Google Colab. Vamos a mostrar: el control deslizante de la FMP, el juego de
la prima justa, el tope de beneficios para Jensen, las simulaciones de la LGN y el TLC, y el pronóstico que se
rompe en abril de 2020. Cada gráfico y número de estas diapositivas fue producido por este mismo programa.""",
        },
    }
