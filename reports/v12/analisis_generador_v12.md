# Generador Dataset_V11y12: análisis de los desplazamientos y ajuste

Código analizado: `Dataset_V11y12.zip`, centrado en `Generate_Dataset_Test_V12.m`, `DisplacementStrainMask.m`,
`Random_Polynomial.m`, `MaximumDisplacement.m`, `DropledSpeckleImage.m` y `warp_sp5.m`.

- **Port a Python:** `speckle_dataset/v12.py`. Las deformaciones (GL, J) coinciden con MATLAB a precisión de máquina (diferencia de 2e-16) sobre las 10 muestras de `Dataset_tests/07-Dec-2026`.
  Las estadísticas de |d|, det J, MIG e intensidad son las mismas.
- **Análisis:** `python -m speckle_dataset.v12_analysis --n 400 --out reports/v12` (2–3 min). Las tablas están en `stats_v12.csv`.
- **Generar el dataset:** `python -m speckle_dataset.generate_v12 --preset propuesta --n 10000 --out <dir> --workers 8`.

## 1. Cómo funciona el generador

Para cada píxel X de la imagen aumentada (134 + 2·d_max):

```
Xs = kx·cos(αxy)·(X−X0) + ky·sin(αyx)·(Y−Y0) + X0        ← "afín modulada"
Ys = kx·sin(αxy)·(X−X0) + ky·cos(αyx)·(Y−Y0) + Y0
x  = R(θ)·(Xs − Xθ) + Xθ + t                              ← rotación + traslación rígidas
kx = 1 + λmax·r1·P1(X,Y),   αxy = αmax·r3·P3(X,Y), …       (4 polinomios independientes)
P  = (1/M)·Σ q_ij U^i V^j,  q ~ U(−1,1),  M = (D+1)(D+2)/2 términos
```

El polinomio **no es el desplazamiento**: sólo modula los coeficientes de un mapa afín centrado en (X0, Y0).
Los valores por defecto son λmax = 0.01, αmax = 0.1 rad, c_max = t_max = 2 px y D = 2.

## 2. Por qué el centro se queda estático y los campos son uniformes

![](fig08_mallas_original.png)

Fila 1: campo completo. Fila 2: lo que queda al quitar traslación y rotación. Fila 3: una sola muestra.

| | D=1 | D=2 | D=3 | D=4 | D=5 | D=6 | spline DICtr |
|---|---|---|---|---|---|---|---|
| fracción rígida de \|d\|² | 0.95 | 0.98 | 0.99 | 0.996 | 0.997 | 0.998 | 0.14 |
| fracción **no afín** ("rareza") | 0.049 | 0.043 | 0.028 | 0.024 | 0.017 | 0.009 | 0.77 |
| RMS deformación | 0.011 | 0.0071 | 0.0049 | 0.0037 | 0.0029 | 0.0024 | 0.073 |
| deformación centro / borde | 0.80 | 0.66 | 0.58 | 0.50 | 0.44 | 0.41 | 0.77 |
| estiramiento / cizalla | 0.34 | 0.44 | 0.46 | 0.53 | 0.58 | 0.58 | 1.44 |
| min det J (mediana) | 0.994 | 0.995 | 0.996 | 0.996 | 0.997 | 0.997 | 0.85 |

Hay cuatro causas en el código, de más a menos importante:

1. **`P` se divide por el número de términos M.** Con D = 1 son 3 términos y con D = 6 son 28.
   La suma de M términos aleatorios crece como √M, así que P se encoge como 1/√M: **a más grado, menos deformación**.
   Con D = 6 el 99.8 % del campo es traslación + rotación.
2. **Los monomios U^k sólo varían cerca de |U| → 1.** El origen del polinomio queda en la parte izquierda/superior (ver punto 3),
   así que la variación de alto grado se concentra en el borde derecho/inferior. Es la mancha oscura abajo a la derecha de la fig. 10.
3. **El origen del polinomio está sesgado.** `Xc = X − r(10)·N/2` mide desde la esquina, no desde el centro.
   El "centro aleatorio" cae en [−N/2, N/2] desde la esquina superior izquierda, nunca en la mitad derecha o inferior.
   Probablemente debía ser `X − X0 − r(10)·N/2`.
4. **La deformación es `P·(X − X0)`.** El término multiplicativo se anula en el centro de la imagen, así que el desplazamiento por deformación es nulo allí y crece hacia fuera.

Además, **la cizalla domina**: αmax = 0.1 rad frente a λmax = 1 %. La relación estiramiento/cizalla es 0.3–0.6, cuando en la spline es 1.4.

![](fig10_centro_estatico.png)

## 3. Qué se puede arreglar sólo con constantes

`lambda_max` y `alpha_max` sólo escalan la amplitud. La forma (la fracción no afín, en torno al 5 %) la fija el código.
Aun así, con constantes se arreglan dos cosas:

| constante | original | **solo constantes** | por qué |
|---|---|---|---|
| `D` | 2 | **1 ó 2, sorteado por muestra** | a más grado, más estático (causa 1) |
| `lambda_max` | 0.01 | **0.15** | compensa el 1/M y equilibra estiramiento y cizalla |
| `alpha_max` | 0.1 | **0.15** | idem |
| `c_max`, `t_max`, `DC_max` | 2, 2, 67 | sin cambio | |

Resultado (preset `solo_constantes`):
- La deformación en el centro iguala a la del borde: centro/borde 0.85.
- Estiramiento/cizalla 1.57, como en la spline.
- RMS de la deformación 0.022 (3 veces más) y min det J 0.94 (p05).
- **Pero la fracción no afín sigue en el 5 %:** los campos siguen siendo "regulares".

## 4. Propuesta: constantes + 4 cambios pequeños de código

| cambio | dónde | efecto |
|---|---|---|
| a) normalizar `P` por su máximo (`P = suma/max(abs(suma(:)))`) en vez de por M | `Random_Polynomial.m` | el grado deja de apagar la deformación |
| b) base de Chebyshev `T_k(U) = cos(k·acos U)` en vez de `U.^k` | `Random_Polynomial.m` | la variación se reparte por toda la imagen |
| c) origen centrado `Xc = X − X0 − r(10)·N/2`, `Xcmax = max(abs(Xc(:)))` | `DisplacementStrainMask.m` | quita el sesgo hacia la esquina inferior derecha |
| d) término aditivo `u += A·Pu`, `v += A·Pv`, con A ~ U(0, 8 px) | `DisplacementStrainMask.m` | desplazamiento no afín que no se anula en el centro |
| constantes: `D ∈ {2,3,4,5}` por muestra, `lambda_max = alpha_max = 0.05` | `Generate_Dataset_Test_V12.m` | |
| `I_ref` sin estirar min-max (ver §6) | `Generate_Dataset_Test_V12.m` | |

![](fig09_mallas_propuesta.png)

| métrica (mediana) | original D=2 | solo constantes | **propuesta (D 2–5)** | spline DICtr v7 |
|---|---|---|---|---|
| fracción rígida | 0.98 | 0.81 | **0.77** | 0.14 |
| fracción **no afín** | 0.043 | 0.052 | **0.26** (0.17 con D=2 → 0.37 con D=5) | 0.77 |
| RMS deformación | 0.0071 | 0.022 | **0.042** | 0.073 |
| max deformación total | 0.014 | 0.041 | **0.084** | 0.17 |
| centro / borde | 0.66 | 0.85 | **0.77** | 0.77 |
| estiramiento / cizalla | 0.44 | 1.57 | **1.43** | 1.44 |
| rugosidad media (1/px) | 1.6e-4 | 3.1e-4 | **1.4e-3** | 5.7e-3 |
| min det J (mediana / p05) | 0.995 / 0.984 | 0.986 / 0.938 | **0.934 / 0.849** | 0.85 / 0.37 |
| max \|d\| px (mediana / p95) | 2.6 / 4.1 | 3.6 / 6.8 | **4.6 / 7.9** | 4.5 / 9.0 |

La propuesta queda donde pediste: deformaciones claramente no afines, con curvaturas y ondulaciones en toda la imagen,
pero **4 veces menos rugosas** que la spline de DICtr y sin plegados: en 5 000 campos de prueba (la mitad con D=5, el peor caso), el det J mínimo fue 0.71 y ninguno llegó a ≤ 0.
El grado regula cuánta "rareza" hay: D = 2 da un 17 % no afín y D = 5 un 37 %.
Si quieres más, sube el rango a `D ∈ {2..7}`; si quieres menos, usa `D ∈ {1..3}`.

![](fig11_metricas_por_configuracion.png)

![](fig12_ejemplos_propuesta.png)

## 5. Cambios en MATLAB (si prefieres seguir generando allí)

`Random_Polynomial.m`, cambios a) y b):
```matlab
U = max(min(X./Xmax, 1), -1);  V = max(min(Y./Ymax, 1), -1);
aU = acos(U);  aV = acos(V);  TU = @(k) cos(k*aU);  TV = @(k) cos(k*aV);
...                                  % en el bucle: U.^k -> TU(k), V.^k -> TV(k),
...                                  % (U.^(k-j)).*(V.^j) -> TU(k-j).*TV(j)
P = suma ./ max(abs(suma(:)));       % en vez de (1/M)*suma
```
`DisplacementStrainMask.m`, cambio c), sustituyendo las líneas de `Xc`, `Yc`, `Xcmax` e `Ycmax`:
```matlab
Xc = X - X0 - r(10)*N/2;  Yc = Y - Y0 - r(11)*M/2;
Xcmax = max(abs(Xc(:)));  Ycmax = max(abs(Yc(:)));
```
Cambio d), justo después de `y = reshape(R(2,:),M,N);`:
```matlab
A_add = disp_strain.A_add * rand;    % disp_strain.A_add = 8 (px)
Pu = Random_Polynomial(D, Xcmax, Ycmax, Xc, Yc);  Pv = Random_Polynomial(D, Xcmax, Ycmax, Xc, Yc);
s = A_add / max(sqrt(Pu(:).^2 + Pv(:).^2));
x = x + s*Pu;  y = y + s*Pv;
```
`Generate_Dataset_Test_V12.m`:
```matlab
disp_strain.lambda_max = 0.05;  disp_strain.alpha_max = 0.05;  disp_strain.A_add = 8;
d_max = MaximumDisplacement(disp_strain) + ceil(disp_strain.A_add);
% dentro del bucle, antes de DisplacementStrainMask:
disp_strain.D = randi([2 5]);
% y en vez de estirar I_ref a [0,255]:
I_ref_inc = uint8(I_ref_inc);
```

## 6. Otros detalles del generador

- **Contraste distinto entre I_ref e I_def.** `I_def` sale de `DropledSpeckleImage` con un rango fijado por ζ (p. ej. [32, 223] con ζ = 0.7),
  pero a `I_ref` se le hace un estiramiento min-max a [0, 255]. En las 10 muestras de prueba, I_ref siempre va de 0 a 255 e I_def no,
  y el MIG de I_ref es un 18 % mayor (45.6 frente a 38.5). La red ve un cambio de contraste que no es parte del desplazamiento.
  Basta con `uint8(I_ref_inc)` (el preset `propuesta` lo hace así).
- `MaximumDisplacement` acota bien el caso original, porque |P| ≤ 1. Con la propuesta hay que sumar la amplitud del término aditivo (lo hace el port).
- El tamaño de 134 deja 172×172 con margen (d_max = 19 en el original y 27 en la propuesta).
