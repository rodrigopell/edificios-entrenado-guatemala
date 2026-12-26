# Antecedentes: modelo de huellas de edificios entrenado para Guatemala

Revisión hecha el 24 de diciembre de 2026. Continúa la de `edificios-samgeo-guatemala` (Grounding DINO + SAM sin entrenar en San Miguel Los Lotes), cuyos antecedentes del caso (erupción del Volcán de Fuego del 3 de junio de 2018, Copernicus EMS EMSR289, UNOSAT, ARIA, HOT) siguen valiendo. Solo se citan fuentes que se abrieron; lo que no se pudo abrir se marca como "sin verificar".

## Imágenes abiertas de alta resolución sobre Guatemala

- **OpenAerialMap**, consulta a su API con el recuadro de Guatemala (24 dic 2026): 37 entradas. Las únicas imágenes satelitales con licencia CC-BY 4.0 dentro de Guatemala son las de DigitalGlobe por la erupción del Fuego en 2018: dos franjas WorldView-3 del 5 de febrero de 2018 a 0.5 m (`DG-10400100377A9B00`, de −90.847 a −90.703; `DG-1040010037B88300`, de −90.959 a −90.813; cada una de unos 16 × 53 km, de Chimaltenango a Escuintla) y dos teselas del 6 de junio de 2018 a 0.31 m. El resto son vuelos de dron de pocas hectáreas (Mixco, Ciudad Satélite, El Campanero, costa de Escuintla) y escenas Maxar de Belice con licencia CC BY-NC 4.0, que no permite uso comercial.
- **Maxar Open Data (catálogo STAC en AWS)**, revisado el 24 dic 2026: ningún evento de Guatemala. El catálogo declara licencia CC-BY-NC-4.0.
- Consecuencia: este proyecto entrena y prueba con la misma fecha y el mismo sensor. Es una prueba limpia de la mejora por entrenamiento, pero no mide cómo generaliza el modelo a otros satélites o fechas.

## Etiquetas de huellas disponibles

| Fuente | Qué es | Guatemala | Fechas | Licencia | Enlace |
|---|---|---|---|---|---|
| Google Open Buildings v3 | Huellas por deep learning con puntaje de confianza (mínimo 0.65; umbrales por celda S2 para 80, 85 y 90 % de precisión) | Incluida | Inferencia de mayo de 2023; fechas de imagen no publicadas | CC BY 4.0 u ODbL | [Open Buildings](https://sites.research.google/open-buildings/) |
| Google Open Buildings 2.5D Temporal v1 | Presencia, conteo fraccional y altura de edificios por año, de Sentinel-2; 4 m efectivos (rásteres a 0.5 m); confianza no calibrada | Incluida (GTM) | Anual, 2016 a 2023 | CC BY 4.0 u ODbL | [Temporal](https://sites.research.google/gr/open-buildings/temporal), [Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings-temporal_v1) |
| Microsoft GlobalMLBuildingFootprints | Huellas de imágenes de Bing (Maxar, Airbus) de 2014 a 2021. Métricas publicadas: Caribe, precisión 92.2 % y exhaustividad 76.8 %; Sudamérica, 95.4 % y 78.0 % | Sin verificar desde el entorno de trabajo (la lista por país no se pudo descargar) | 2014-2021 | CDLA Permissive 2.0 | [GitHub](https://github.com/microsoft/globalmlbuildingfootprints) |
| Overture Maps, tema buildings | Combina OpenStreetMap (prioridad), Esri, Microsoft, Google Open Buildings y otras; empareja por IoU > 0.5; las fuentes de aprendizaje automático solo llenan huecos | Incluida | Versión 2026-12-16.0 | ODbL | [Guía](https://docs.overturemaps.org/guides/buildings) |
| OpenStreetMap | Mapeo comunitario; HOT activó en 2018 el trazado de más de 17,000 estructuras alrededor del Volcán de Fuego (ver antecedentes de la v1) | Incluida | Varias | ODbL | dentro de Overture |

El proyecto usa **Overture** como etiqueta, porque ya junta las demás sin duplicados y guarda la fuente de cada huella, y **Open Buildings Temporal** para quitar las huellas que aparecen en 2023 pero no en 2018. No se pudo contar cuántas huellas hay en la zona de entrenamiento: el catálogo de Overture no era accesible desde el entorno donde se armó el repositorio; el cuaderno lo cuenta al correr.

## Modelos y trabajos relacionados

| Trabajo | Tipo | Qué hace | Datos | Enlace | Fecha |
|---|---|---|---|---|---|
| Gao, "SAM4Refugee" | Investigación | Ajusta SAM con adaptadores (codificador congelado, decodificador ajustado) a 1024 px para edificios en campamentos de refugiados; supera a U-Net y FPN en IoU (0.58 a 0.73) y pierde menos cuando hay pocos datos | Imágenes de 0.1 a 0.5 m; una RTX 3090, lote 1 | [arXiv 2407.11381](https://arxiv.org/abs/2407.11381) | 2024 |
| Uso de una CNN como generadora de indicaciones para SAM | Investigación | Una U-Net o D-LinkNet propone cajas o puntos y SAM redibuja; IoU sube de 2 a 5 puntos en WHU Buildings | WHU, Massachusetts, AICrowd | [arXiv 2310.01845](https://arxiv.org/abs/2310.01845) | 2023 |
| He et al., Mask R-CNN | Investigación | Segmentación de instancias (detector + máscara por objeto); se usa la implementación de torchvision (ResNet-50 FPN v2, licencia BSD) | COCO | referencia del método, no se abrió en esta revisión | 2017 |
| Hu et al., LoRA | Investigación | Ajuste de bajo rango: se entrenan matrices pequeñas junto a las capas congeladas | General | arXiv 2106.09685 (referencia del método, no se abrió en esta revisión) | 2021 |
| Esri, Building Footprint Extraction | Empresa | Mask R-CNN preentrenado para imágenes de 10 a 40 cm; requiere ArcGIS (ver antecedentes de la v1) | EE. UU. | ArcGIS | sin fecha |

Se dejó fuera YOLO (Ultralytics) porque su licencia AGPL obliga a abrir el código de cualquier servicio que lo use, lo que no encaja con una posible startup.

## Costo de cómputo en Colab

Según la medición publicada por mccormickml.com (revisada el 10 de marzo de 2026, sur de California), Colab descuenta por hora 1.19 unidades con una T4, 1.71 con una L4, 5.40 con una A100 de 40 GB y 7.52 con una A100 de 80 GB, a 0.10 USD por unidad. Las tarifas pueden cambiar; el cuaderno mide la velocidad real y proyecta horas y unidades antes de entrenar.

## Qué aporta este proyecto

- Primer modelo de huellas de edificios **entrenado con etiquetas abiertas sobre imagen abierta de Guatemala**, con todo el proceso reproducible en Colab.
- Mide, en la misma zona y los mismos bloques de prueba, cuánto mejora el entrenamiento frente a la versión sin entrenar (Grounding DINO + SAM), con Copernicus EMS como referencia independiente y de la misma fecha.
- Separa el aporte de cada pieza: Mask R-CNN solo, Mask R-CNN + SAM original y Mask R-CNN + SAM ajustado con LoRA.
- Lo que **ya existe**: Google, Microsoft y Overture ya publican huellas para Guatemala, con imágenes posteriores o sin fecha por edificio. Este proyecto no las reemplaza; las usa como etiquetas y reconstruye las huellas de una fecha conocida (febrero de 2018).

## Referencias

- Copernicus Emergency Management Service (2018). EMSR289: Volcanic eruption in Guatemala. © European Union.
- Gao, Y. (2024). Leveraging Segment Anything Model in Identifying Buildings within Refugee Camps (SAM4Refugee) from Satellite Imagery for Humanitarian Operations. arXiv:2407.11381.
- He, K., Gkioxari, G., Dollár, P. y Girshick, R. (2017). Mask R-CNN. ICCV.
- Hu, E. J. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
- Kirillov, A. et al. (2023). Segment Anything. arXiv:2304.02643.
- Google Research. Open Buildings v3 y Open Buildings 2.5D Temporal. CC BY 4.0 u ODbL.
- Microsoft. GlobalMLBuildingFootprints. CDLA Permissive 2.0.
- Overture Maps Foundation. Buildings theme, versión 2026-12-16.0. ODbL.
- McCormick, C. (2024, revisado 2026). Colab GPUs Features & Pricing. mccormickml.com.
