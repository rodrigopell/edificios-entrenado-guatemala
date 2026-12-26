# Huellas de edificios entrenadas para Guatemala: Mask R-CNN + Segment Anything ajustado con LoRA

Cuaderno de Google Colab que **entrena** un modelo de huellas de edificios con imágenes WorldView-3 abiertas de 0.5 m (5 de febrero de 2018) y etiquetas abiertas de Overture Maps, limpiadas con la propia imagen (se quitan las que caen sobre vegetación y se corrige su desfase), en Antigua Guatemala, Ciudad Vieja, Chimaltenango y alrededores. Lo prueba en **San Miguel Los Lotes** (Escuintla), fuera del entrenamiento, contra Copernicus EMS y contra la versión sin entrenar del repositorio [edificios-samgeo-guatemala](https://github.com/rodrigopell/edificios-samgeo-guatemala). Se prueba en una GPU T4 con un recorte pequeño y se entrena en una A100 cambiando una sola variable.

**Autor:** Rodrigo Pellecer, Ingeniero Ambiental (Universidad Anáhuac Cancún).

> **Estado (26 dic 2026):** la versión 2 es la principal (Mask R-CNN en T4, SAM en A100, 25 dic). Supera a la versión sin entrenar por píxel (IoU de edificio 0.31 contra 0.21 con Copernicus EMS) y encuentra entre 1.7 y 2 veces más edificios de Copernicus, pero sigue siendo menos precisa por objeto. La primera corrida entrenada (24-25 dic) se conserva como antecedente en `notebooks/anteriores/` y `outputs/corrida1/`.

## Por qué

La versión sin entrenar (Grounding DINO + SAM) fue precisa pero encontró pocos edificios en Los Lotes: precisión por objeto de 0.30 a 0.32 y exhaustividad de 0.06 a 0.16. Perdía sobre todo las casas pequeñas y de techo oscuro, y su conclusión fue que hacía falta entrenar con huellas de la zona. Este proyecto hace ese entrenamiento y mide la mejora en los mismos bloques de prueba.

## Objetivos

1. Entrenar un detector de instancias (Mask R-CNN) y ajustar Segment Anything (SAM) con LoRA para huellas de edificios en la imagen WorldView-3 del 5 de febrero de 2018.
2. Medir en San Miguel Los Lotes, contra Copernicus EMS EMSR289 y Overture, cuánto mejora frente a Grounding DINO + SAM sin entrenar, en los mismos bloques de prueba de 100 m.
3. Separar el aporte de cada pieza: Mask R-CNN solo, Mask R-CNN + SAM original y Mask R-CNN + SAM ajustado.
4. Contar edificios y área techada dentro del flujo piroclástico del 3 de junio de 2018.
5. Dejar huellas de una fecha conocida listas para agregarles altura (paso hacia SIG y 3D).

## Área de estudio

| Zona | Recuadro (oeste, sur, este, norte; WGS84) | Uso | Archivo |
|---|---|---|---|
| Entrenamiento, modo completo | −90.845, 14.455, −90.705, 14.700 (unos 15 × 27 km) | Alotenango, Ciudad Vieja, Antigua Guatemala, Jocotenango, Sumpango, Chimaltenango (parte este) | `data/aoi_entrenamiento_completo.geojson` |
| Entrenamiento, modo prueba | −90.775, 14.515, −90.755, 14.535 (unos 2 × 2 km) | Ciudad Vieja | `data/aoi_entrenamiento_prueba.geojson` |
| Prueba independiente | −90.8419, 14.4024, −90.8122, 14.4260 (836.8 ha) | San Miguel Los Lotes, igual al AOI06 de Copernicus EMS | `data/aoi_san_miguel_los_lotes.geojson` |

Proyección de trabajo: UTM 15 N (EPSG:32615), píxel de 0.5 m. Ninguna tesela de entrenamiento queda a menos de 1 km de Los Lotes.

## Datos

| Dato | Producto | Acceso |
|---|---|---|
| Imagen | DigitalGlobe WorldView-3, 5 feb 2018, 0.5 m: `DG-10400100377A9B00` (franja este) y `DG-1040010037B88300` (franja oeste), CC-BY 4.0 | COG en OpenAerialMap; el cuaderno lee solo cada tesela |
| Etiquetas | Overture Maps, tema buildings (OpenStreetMap, Esri, Microsoft, Google Open Buildings), ODbL | Librería `overturemaps` |
| Filtro de fecha (opcional) | Google Open Buildings 2.5D Temporal v1, `building_presence` de 2018 y 2023, CC BY 4.0 u ODbL | Earth Engine (necesita un proyecto de Google Cloud) |
| Prueba independiente | Copernicus EMS EMSR289 AOI06, Grading Map v1: 363 edificios afectados, completo dentro del flujo piroclástico | Paquete vectorial público de CEMS |
| Comparación | Huellas de la versión sin entrenar (149, corrida del 24 dic 2026) | GeoJSON del repositorio `edificios-samgeo-guatemala` |
| Modelos | Mask R-CNN ResNet-50 FPN v2 (torchvision, COCO); SAM ViT-B (prueba) y ViT-H (completo), Apache 2.0 | Descarga automática |

URL exactas en `data/imagenes_oam.csv` y `data/referencias.csv`. `scripts/verificar_datos.py` comprueba que siguen disponibles (corrido el 24 dic 2026: las dos imágenes, el paquete de CEMS y las huellas de la v1 respondieron).

En OpenAerialMap no hay otras imágenes satelitales de Guatemala con licencia abierta; las escenas Maxar de Belice que tocan Petén tienen licencia no comercial. Detalle en `docs/antecedentes.md`.

## Método

1. **Bloques y teselas.** La zona de entrenamiento se divide en bloques de 1 km: 75 % entrenamiento, 10 % validación (umbrales y mejor checkpoint) y 15 % prueba urbana (solo medir). Cada bloque se parte en teselas de 512 × 512 px (256 m). Se descartan teselas con nubes o huecos.
2. **Etiquetas.** Huellas de Overture recortadas a cada tesela. En la versión 2 se quitan las huellas cuyo interior es vegetación en la imagen de 2018 (índice de verdor ExG mayor de 0.12). Con un proyecto de Earth Engine (opcional, apagado en las corridas publicadas) también se quitan las que Open Buildings Temporal marca con presencia menor de 0.25 en 2018 y mayor o igual a 0.50 en 2023. Las teselas de entrenamiento necesitan al menos 3 huellas, salvo un 25 % de teselas con menos (campos, bosque, barrancas; 15 % en la primera corrida), para que el modelo aprenda el fondo rural de zonas como Los Lotes.
3. **Mask R-CNN** (una clase, edificio), con las teselas ampliadas ×2 (una casa de 8 m pasa de 16 a 32 px), anclas con proporciones de 1:4 a 4:1 para las naves alargadas, aumentos por giro y brillo, precisión mixta y checkpoints en Drive.
4. **Desfase de etiquetas.** Las huellas de Overture se trazaron sobre otras imágenes. En cada bloque se compara la máscara de un Mask R-CNN con la de las etiquetas por correlación de fase; si el desfase está entre 0.75 y 6 m, se corren las etiquetas del bloque. En la versión 2 el desfase se mide antes de entrenar, con el modelo de la primera corrida, en todos los bloques (incluidos validación y prueba urbana), y los bloques sin medida reciben el desfase mediano.
5. **SAM ajustado con LoRA.** Matrices de rango 8 en la atención del codificador de imagen y decodificador de máscaras completo; el resto, congelado. Recibe la tesela a 1024 px y una caja por edificio (con perturbación aleatoria en el entrenamiento, las cajas de Mask R-CNN en la inferencia). Pérdida focal + Dice.
6. **Umbral de puntaje** de cada modelo: el de mejor F1 por objeto en validación.
7. **Evaluación.** Por píxel (exactitud global, IoU y F1 por clase, mIoU, Kappa, matriz de confusión) y por objeto (precisión, exhaustividad y F1 con IoU ≥ 0.5). En Los Lotes se usan **los mismos 622 bloques de prueba de la versión sin entrenar** (misma grilla y semilla), con CEMS completo solo dentro del flujo piroclástico. Se comparan cuatro conjuntos: v1 sin entrenar, Mask R-CNN, Mask R-CNN + SAM original y Mask R-CNN + SAM ajustado.
8. **Aplicación.** Edificios y área techada dentro del flujo piroclástico y cruce con el grado de daño de CEMS.

## Resultados

### Modo prueba (T4, 24 dic 2026)

Sirvió para comprobar el cuaderno, no para medir calidad: Mask R-CNN vio 32 teselas durante 2 épocas y SAM ViT-B 30 pasos, y ningún puntaje llegó a 0.6. Lo que sí confirma:

- La evaluación reproduce exactamente las cifras publicadas de la versión sin entrenar en los mismos bloques (IoU de edificio 0.210 y precisión por objeto 0.320 con CEMS), así que la comparación con el modelo entrenado es directa.
- Hay desfase real entre Overture y la WorldView-3: en dos bloques de Ciudad Vieja se midieron 1.6 y 2.8 m, y se corrigieron.
- Con tan poco entrenamiento, el modelo marca muchos objetos falsos en Los Lotes (2,130 huellas, contra 363 de CEMS y 466 de Overture) y fragmenta las naves alargadas. Por eso, antes del modo completo se agregaron anclas alargadas y más teselas rurales.

### Versión 2 (25 dic 2026), resultado principal

Mask R-CNN se entrenó 16 épocas en una T4 (1.25 s por paso, unas 4.2 h) y SAM ViT-H + LoRA 2 épocas en una A100 de 40 GB (1.0 s por paso, 0.48 h, 2.6 unidades de Colab). Teselas: 2,549 de entrenamiento, 375 de validación y 578 de prueba urbana. De 146,582 huellas de Overture en las teselas se quitaron 30,304 (20.7 %) por tener interior de vegetación en la imagen de 2018. El desfase se midió en 179 bloques (mediana 1.15 m) y se corrigió en 140; el resto recibió el desfase mediano (0.88 m al oeste y 0.5 m al norte). Sin filtro de Earth Engine. `mrcnn_verdor` y `mrcnn_sam_ajustado_verdor` son los mismos modelos quitando sus predicciones con interior de vegetación. El mejor en validación fue `mrcnn_verdor` (F1 por objeto 0.256). Cifras de `outputs/tablas/`.

![Acercamiento a la aldea de San Miguel Los Lotes: v1, modelos entrenados y referencias](outputs/figuras/05_mapa_final_comparacion.png)

**Los Lotes, mismos bloques de prueba de la versión sin entrenar, referencia Copernicus EMS (dentro del flujo):**

| Modelo | IoU edificio | F1 edificio | Kappa | Precisión (objeto) | Exhaustividad (objeto) | F1 (objeto) | Huellas en Los Lotes |
|---|---|---|---|---|---|---|---|
| Grounding DINO + SAM sin entrenar (v1) | 0.210 | 0.347 | 0.343 | 0.320 | 0.062 | 0.103 | 149 |
| Mask R-CNN | 0.296 | 0.457 | 0.452 | 0.099 | 0.154 | 0.120 | 1,183 |
| Mask R-CNN, sin vegetación | 0.302 | 0.463 | 0.459 | 0.105 | 0.154 | 0.125 | 767 |
| Mask R-CNN + SAM ajustado | 0.302 | 0.464 | 0.459 | 0.092 | 0.154 | 0.115 | 1,239 |
| Mask R-CNN + SAM ajustado, sin vegetación | 0.312 | 0.476 | 0.471 | 0.088 | 0.185 | 0.119 | 1,091 |
| Mask R-CNN + SAM original | 0.303 | 0.465 | 0.460 | 0.077 | 0.108 | 0.090 | 1,120 |

**Referencia Overture (todo Los Lotes, bloques de prueba):** IoU de edificio 0.405 con Mask R-CNN sin vegetación (v1: 0.290), pero F1 por objeto 0.091 (v1: 0.148), porque la precisión por objeto baja de 0.296 a 0.070.

**Otras cifras:**
- Contra todos los edificios de CEMS en prueba (235), la exhaustividad por objeto sube de 0.162 (v1) a 0.268 (Mask R-CNN sin vegetación) y 0.323 (SAM ajustado sin vegetación).
- Dentro del flujo piroclástico, Mask R-CNN sin vegetación cuenta 259 huellas y 17,637.5 m² de techo, contra 206 edificios y 15,163.9 m² de CEMS (v1: 38 huellas y 10,167.5 m²).
- Prueba urbana (bloques de 1 km no usados para entrenar, contra Overture corregido y limpio): F1 por objeto de 0.262 a 0.276, contra 0.066 a 0.074 en la primera corrida.

### Primera corrida entrenada (24-25 dic 2026), descartada

Mask R-CNN 8 épocas y SAM ViT-H 2 épocas en A100 (0.77 h y 4.1 unidades para Mask R-CNN), sin limpieza por verdor y con desfase corregido solo en 19 bloques. En Los Lotes marcó unas 4,860 huellas, y el 71 % eran cuadros de menos de 40 m² sobre vegetación (calculado de su GeoJSON). Contra CEMS: IoU de edificio 0.103 a 0.126 y precisión por objeto 0.012 a 0.025. Prueba urbana: F1 por objeto 0.066 a 0.074. Su cuaderno está en `notebooks/anteriores/01_edificios_entrenado_guatemala_corrida1.ipynb` y sus figuras, tablas y huellas en `outputs/corrida1/`.

### Interpretación

1. **La versión 2 supera a la v1 por píxel y en cobertura:** IoU de edificio 0.30 a 0.31 contra 0.21 con CEMS, y 0.40 contra 0.29 con Overture. Encuentra entre 1.7 y 2 veces más edificios de CEMS y estima el área techada del flujo con un 16 % de diferencia (la v1 quedaba un 33 % por debajo).
2. **La v1 sigue siendo más precisa por objeto:** acierta casi un tercio de lo que marca; la versión 2, cerca de un décimo. Con CEMS el F1 por objeto queda algo mejor en la versión 2 (0.125 contra 0.103); con Overture, mejor en la v1 (0.148 contra 0.091).
3. **Limpiar las etiquetas fue el cambio que importó:** con las mismas imágenes y el mismo modelo, la prueba urbana pasó de F1 0.07 a 0.27 y los cuadros sobre árboles casi desaparecieron.
4. **SAM ajustado aporta poco:** sube un poco la exhaustividad y el IoU de edificio, pero no la precisión. Mask R-CNN solo, sin predicciones sobre vegetación, es el mejor en validación y el más sencillo.
5. **Para qué sirve cada uno:** para medir área construida o exposición, la versión 2; para un conteo con pocos falsos, la v1.

## Limitaciones

- **Una sola imagen.** Entrenamiento y prueba usan la misma escena de 2018 y el mismo sensor. El modelo puede fallar en otras imágenes (otros satélites, fechas, ángulos o resoluciones).
- **Etiquetas imperfectas.** Overture se trazó sobre imágenes de otras fechas: puede haber edificios que faltan, que sobran o que están corridos. El filtro temporal usa un producto de 4 m con confianza no calibrada, y sin proyecto de Earth Engine no se aplica. Las métricas de validación y de prueba urbana miden el acuerdo con esas etiquetas, no la verdad.
- **Prueba independiente pequeña.** Copernicus EMS en Los Lotes tiene 363 edificios, y solo los del flujo piroclástico sirven para medir precisión.
- **Desfase.** La corrección por bloque es una traslación; no corrige distorsiones dentro del bloque. Solo se corrigen las etiquetas de entrenamiento: validación y prueba urbana usan las huellas tal como vienen, así que sus cifras pueden quedar algo por debajo de la realidad.
- **Costo.** Las horas y unidades de Colab son una proyección del propio cuaderno con las primeras pasadas y cubren solo el entrenamiento; la inferencia en validación, prueba urbana y Los Lotes se suma aparte. Las tarifas de Colab pueden cambiar.

## Cómo correrlo en Colab

1. Abre [colab.research.google.com](https://colab.research.google.com), **Archivo > Subir cuaderno** y sube `notebooks/01_edificios_entrenado_guatemala.ipynb`.
2. **Prueba (T4 gratuita):** entorno **GPU T4**, cambia a `MODO = "prueba"` y corre todo (**Entorno de ejecución > Ejecutar todas**). Calculo unos 15 a 30 minutos (sin medir en T4). Imprime la velocidad de cada modelo.
3. El filtro de 2018 viene apagado (`FILTRO_TEMPORAL_2018 = False`) para que el cuaderno corra sin pausas. Para usarlo, ponlo en `True`, crea un proyecto de Google Cloud con Earth Engine y guarda su id en los **Secrets** de Colab (ícono de llave) con el nombre `EE_PROYECTO`.
4. **Entrenamiento final:** deja `MODO = "completo"` (valor por defecto). `VERSION_CORRIDA = "v2"` guarda checkpoints y salidas en carpetas propias, sin pisar las de la primera corrida. Para ahorrar unidades, corre primero las secciones 1 a 7 con un entorno sin GPU o con T4 (descargan teselas y etiquetas a Drive). Después cambia el entorno a **A100** y corre todo.
5. Antes de entrenar, el cuaderno imprime las horas y las unidades previstas para Mask R-CNN y para SAM. Si pasan de `HORAS_MAX` (4 h), se detiene. En una T4, SAM pasa solo a lote 1 y, si falta memoria con ViT-H, a ViT-B. Si Colab se reinicia, vuelve a correr todo: continúa desde Drive.
6. Al final se descarga `outputs_<modo>.zip`; descomprímelo en `outputs/`.

Requiere Colab de pago (Pro o unidades) para la A100. Los pesos ajustados quedan en Drive (`edificios_entrenado/checkpoints/`), no en el repositorio.

## Estructura del repositorio

```
edificios-entrenado-guatemala/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_edificios_entrenado_guatemala.ipynb          versión 2 (principal)
│   └── anteriores/01_edificios_entrenado_guatemala_corrida1.ipynb
├── data/        recuadros de las zonas, imágenes y referencias
├── scripts/     verificar_datos.py
├── docs/        antecedentes.md
└── outputs/     figuras, tablas y vectores de la versión 2
    └── corrida1/  figuras, tablas y huellas de la primera corrida entrenada
```

## Siguiente paso

- **Bajar los falsos por objeto,** la principal debilidad de la versión 2: revisar el umbral de puntaje y el área mínima de las huellas en validación.
- **Después:** activar el filtro de Open Buildings Temporal 2018, medir con IoU ≥ 0.3 además de 0.5 y revisar qué fuente de Overture da mejores etiquetas.
- **Mask2Former:** el cuaderno ya tiene `MODELO_INSTANCIAS` y una función `crear_modelo_instancias()` con el lugar para agregarlo; el conjunto de datos entrega máscaras por instancia que se convierten al formato de Mask2Former.
- **Altura:** llenar `altura_m` con `building_height` de Open Buildings Temporal 2018 y extruir en QGIS 3D.

## Referencias

- Imágenes: DigitalGlobe (hoy Maxar), en OpenAerialMap con licencia CC-BY 4.0.
- Copernicus Emergency Management Service (2018). EMSR289, AOI06 San Miguel Los Lotes, Grading Map v1. © European Union.
- Overture Maps Foundation. Buildings theme. ODbL.
- Google Research. Open Buildings 2.5D Temporal Dataset. CC BY 4.0 u ODbL.
- He, K. et al. (2017). Mask R-CNN. ICCV.
- Kirillov, A. et al. (2023). Segment Anything. arXiv:2304.02643.
- Hu, E. J. et al. (2021). LoRA. arXiv:2106.09685.
- Gao, Y. (2024). SAM4Refugee. arXiv:2407.11381.
- Antecedentes completos: `docs/antecedentes.md`.
