# Análisis del dataset sintético: speckle gaussiano + desplazamientos

Regenerar todo: `python -m speckle_dataset.analyze --n 2000 --out reports` (unos 4 min en 4 CPU, semilla 0).
Datos numéricos: `reports/stats_deformacion.csv` y `reports/stats_speckle.csv`.

## 0. Qué código se ha analizado

| Pieza | Dónde está | Estado |
|---|---|---|
| `Gaussian_Speckle_Function.m` + script de ejemplo (el que pasaste en el chat) | **No está en ningún repo de GitHub** (revisados `DICtr`, `DeepDIC` con todas sus ramas y los repos recientes) | Portado 1:1 a Python en `speckle_dataset/speckle.py` |
| Generador de desplazamientos **por polinomios** | **No lo he encontrado** en ningún repo | Implementado en `speckle_dataset/displacements.py::polynomial_field` siguiendo lo descrito (ver supuestos abajo) |
| Generador que se usa **ahora** en `DICtr` (datasets v1…v7) | `DICtr/datasets/generator_*/generate_deform.py` | Es una **spline bicúbica** sobre nodos aleatorios N(0, σ) cada 24–60 px, no un polinomio. Portado como `spline_field_dictr` y usado como referencia |
| Métricas (rugosidad, det J, deformación total) | `DICtr/datasets/metrics_deformation.py` | Mismas definiciones, para que los números sean comparables con los informes previos |

Supuestos del generador polinómico (cámbialos si tu versión es distinta):
`u, v = Σ_{i+j≤n} a_ij ξ^i η^j`, con `a_ij ~ N(0,1)` independientes para u y v y coordenadas centradas
con la misma escala en x e y (`ξ = (X−N/2)/100`, `η = (Y−M/2)/100`; en 200×100, ξ ∈ [−1, 1] y η ∈ [−½, ½]).
Después el campo se escala para que `max|d| = A`, con `A ~ U(0.5, 5) px`. Imagen de 200×100, K = 250, σ = 3 y a = 1, como en el script.

Para la spline se usa la configuración v7: rejilla ∈ {24, 36, 48, 60} y σ ∈ {0.5, 2.5}.
Nota: el código original de DICtr **falla** (`mx must be > kx`) si la imagen mide menos de unos 3 nodos por eje
(p. ej. 100 px de alto con rejilla de 60). Aquí se genera sobre un cuadrado de 200×200 y se recorta el centro.

## 1. El esquema speckle analítico (fig01)

![](figs/fig01_ejemplo_script.png)

`I_ref(X) = I_cur(X + u(X))` se evalúa **analíticamente**: no hay warping ni interpolación.
En DICtr el warping era la principal fuente de error de reconstrucción (v1 3.15 % → v4 0.0015 % sólo al cambiar warping y bordes).
Con este esquema ese error es cero por construcción, así que es una ventaja clara del enfoque.

## 2. Mallas deformadas por tipo de generador (fig02, fig03)

![](figs/fig02_mallas_superpuestas.png)

En cada panel hay 8 muestras aleatorias superpuestas, todas normalizadas a max|d| = 3 px y amplificadas ×5. El gris es la malla de referencia.

- **Grado 1 (afín):** traslación, rotación, estiramiento y cizalla homogéneos. Las líneas siguen rectas.
- **Grado 2:** aparece una curvatura suave y global (flexión, tipo "barril").
- **Grados 3–5:** la curvatura se acumula **en los bordes y las esquinas**. El centro apenas cambia respecto al grado 2.
- **Spline v7:** ondulaciones locales repartidas por toda la imagen, con longitud de onda de unos 24–60 px.

![](figs/fig03_galeria_campos.png)

## 3. Sesgos de los desplazamientos

### 3.1 Sesgo espacial (fig04): el máximo está siempre en las esquinas

![](figs/fig04_sesgo_espacial.png)

- En los polinomios, el máximo de |d| cae en uno de los **cuatro bloques de esquina de 10×10 px**
  en el 100 % de las muestras con grado 1 y en el 87–88 % con grados 2–5. En la spline aparece repartido.
- El desplazamiento medio en el centro baja con el grado: un 46 % del máximo con grado 1, un 32 % con grado 3 y un 27 % con grado 5.
- La deformación (columna derecha) se concentra en los bordes laterales, y más cuanto mayor es el grado.
  Con grado 1 es uniforme. Con la spline es homogénea.
- Consecuencia: una red entrenada sólo con polinomios ve casi siempre gradientes grandes en los bordes y un centro casi rígido.

### 3.2 Distribuciones por muestra (fig05)

![](figs/fig05_distribuciones_deformacion.png)

| métrica (mediana [p05–p95]) | g1 | g3 | g5 | spline v7 |
|---|---|---|---|---|
| max deformación total | 0.015 [0.004–0.036] | 0.044 [0.012–0.10] | 0.069 [0.017–0.15] | 0.14 [0.035–0.63] |
| rugosidad media ‖∇²d‖ (1/px) | 0 | 4.5e-4 | 6.7e-4 | 5.4e-3 [8.5e-4–3.5e-2] |
| min det J | 1.00 | 0.98 [0.92–1.00] | 0.97 [0.88–1.00] | 0.87 [0.42–0.97] |
| fracción de \|d\|² que es traslación | 0.68 | 0.55 | 0.51 | 0.06 |
| anisotropía ‖∂d/∂x‖/‖∂d/∂y‖ | 1.03 | 1.41 | 1.90 | 0.95 |
| rotación RMS / deformación RMS | 0.32 | 0.38 | 0.39 | 0.41 |

Lectura:
- **La traslación domina en los polinomios.** El término constante y los lineales se llevan entre la mitad y dos tercios de la energía.
  Gran parte del dataset sería "mover la imagen", que es lo más fácil de aprender.
- Con la misma amplitud, los polinomios son **unas 10 veces menos rugosos** que la spline de DICtr y deforman entre 2 y 10 veces menos.
  El rango de dificultad es claramente más bajo que el de los datasets v1–v7.
- **Anisotropía.** En una imagen de 200×100 con escala isótropa, los términos en η quedan atenuados (η ≤ ½).
  Por eso, a partir de grado 3 la variación es sobre todo a lo largo de x (ratio de 1.4 a 1.9).
  Si se escala cada eje por separado ocurre lo contrario (ratio 0.5, fig07).
  La causa es la imagen rectangular: con imágenes cuadradas (p. ej. 128×128) el problema desaparece.
- La relación rotación/deformación es parecida en todos los generadores (≈0.4), así que ahí no hay sesgo.

### 3.3 Jacobiano (fig06)

![](figs/fig06_jacobiano.png)

- Con las amplitudes actuales (≤ 5 px), **ninguna muestra pliega** (det J ≤ 0) en ningún generador.
- Con max|d| = 5 px, el det J de los polinomios está entre 0.9 y 1.1. En la spline la cola llega a 0.7 y 1.3.
- Si se sube la amplitud, la spline empieza a plegar a partir de unos 10 px (29 % de las muestras a 20 px, 86 % a 40 px).
  Los polinomios aguantan mucho más: a 40 px pliega el 15 % con grado 5 y el 11 % con grado 4.
- Para el dataset grande conviene descartar o regenerar las muestras con `min det J < ~0.5`. Con los rangos actuales es raro que ocurra.

### 3.4 Base del polinomio (fig07)

![](figs/fig07_base_polinomio.png)

Con **monomios** la energía se va a las esquinas. Con **polinomios de Legendre** el desplazamiento se reparte de forma algo más uniforme por la imagen.
La anisotropía la decide la forma de la imagen, no la base.

## 4. Textura de la imagen speckle (fig08)

![](figs/fig08_speckle_textura.png)

Configuración actual (K = 250 en 200×100, σ = 3, a = 1; 200 imágenes):

| métrica | valor |
|---|---|
| intensidad media | 0.68 ± 0.005 |
| máximo | 3.8 (p05–p95: 3.3–4.6) |
| píxeles con I > 1 (se saturarían al pasar a 8 bits con a = 1 → 255) | **26 %** |
| píxeles casi negros (I < 0.05) | 11 % |
| MIG (gradiente medio de intensidad) | 0.157 ± 0.003 |
| radio de autocorrelación al 50 % | 4.9 px (motas de ~10 px de diámetro) |
| entropía en 8 bits | 6.6 bits |

Puntos importantes:
1. **Oscurecimiento en el borde.** Los centros se generan en [0, N]×[0, M], así que en los primeros ~6 px (≈2σ) la intensidad media cae de 0.70 a 0.40.
   Además, `I_ref` muestrea en X + u, de modo que con desplazamientos hacia fuera "entra" textura vacía.
   Solución ya implementada: `make_gparam(..., pad=p)` reparte los centros con un margen `p ≥ 3σ + max|d|` y escala K para mantener la densidad.
   La curva azul muestra que así desaparece el efecto.
2. **Rango dinámico.** Como es una suma de gaussianas sin normalizar, el máximo llega a unas 4 veces a.
   Hay que fijar cómo se cuantiza: normalizar por un percentil (p. ej. p99.5) o elegir a, K y σ para que la saturación sea pequeña.
3. **Barrido K × σ** (fila inferior, con margen). El MIG crece con K y se satura hacia K ≈ 600.
   Con σ ≤ 1.5 domina el fondo negro (más del 50 %); con σ ≥ 4 y K ≥ 400 casi todo satura.
   Zona razonable: σ entre 2 y 3, con K entre 250 y 400 por cada 20 000 px².

## 5. Recomendaciones para el dataset de ~10 000 imágenes

1. **Imagen cuadrada** (p. ej. 128×128 como DICtr, o 256×256) para eliminar la anisotropía.
2. **Margen en los centros** de las gaussianas (`pad`), y un recorte final si se quiere un borde válido como en DICtr.
3. **Mezcla de generadores:** polinomios de grado 0–5 (mejor con base de Legendre) más splines/campos locales.
   Sólo con polinomios, el dataset es demasiado fácil y está sesgado a las esquinas.
4. **Amplitud:** muestrear A log-uniforme (p. ej. 0.1–10 px) y, opcionalmente, **controlar por deformación máxima** en vez de por desplazamiento máximo.
   Así los grados altos no quedan con deformaciones minúsculas.
5. **Reducir la traslación:** restar la media del campo y añadir la traslación como un término aparte con su propio rango.
6. **Variar el speckle:** σ ∈ [2, 4], densidad ∈ [0.0125, 0.02] px⁻², amplitudes a_k ligeramente aleatorias, cuantización a 8 bits y ruido de cámara (el `ParamNoise` de DICtr).
7. **Guardar por muestra** las métricas de `deformation_metrics` y `image_metrics` (min det J, rugosidad, MIG…) para poder filtrar y estratificar después.
