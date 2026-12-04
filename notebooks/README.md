# Notebooks

Pipeline numerado en orden de ejecución. Convención de nombres: `NN_tema.ipynb` (opcionalmente `NN_tema_autor.ipynb` para notebooks de experimentación personal).

| Notebook | Etapa | Responsable | Produce |
|---|---|---|---|
| `00_exploracion.ipynb` | Exploración de datos (hecha) | — | hallazgos |
| `01_datos_validacion.ipynb` | Parte 1 · Datos, limpieza y validación | Jose Angel Morales Nuñez | `data/processed/p1/` (dataset limpio, folds, métrica) |
| `01_analisis_jose.ipynb` | Análisis que respaldan las decisiones de la Parte 1 | Jose Angel Morales Nuñez | nada (solo lectura) |
| `02_modelo_geometrico.ipynb` | Parte 2 · Trayectoria base geométrica y sigma (OOF) | Jorge Ogarrio León | `data/processed/p2/pred_geom.parquet`, `pred_geom_test.parquet`, `dip_field.parquet`, `sigma_curve.parquet` |
| `02_exploracion_jorge.ipynb` | Exploración que respalda la Parte 2 | Jorge Ogarrio León | nada (solo lectura) |
| `02_remodelado_jorge.ipynb` | Desarrollo extenso del modelo híbrido con corte y su validación LOFO | Jorge Ogarrio León | `data/processed/p2/remodelado/` (auxiliar, no lo usa la Parte 3) |
| `03_correlacion_gr.ipynb` | Parte 3 · Correlación de GR (HMM con prior) y predicción final | Ruben Romero | `data/processed/p3/pred_final.parquet`, `pred_final_test.parquet`, `pred_gr.parquet`, `submissions/<fecha>_hmm_gr_prior.csv`, `reports/figures/p3/` |

Los datos se descargan con `make data` (ver README del repo). Dependencias: 02 y 03 necesitan 01; 03 necesita además 02. Los contratos de entrada/salida están en la cabecera de cada notebook.

Reglas:
- Rutas relativas a la raíz del repo: `../data/raw/`, `../submissions/`.
- Los outputs se limpian al commitear (`nbstripout` via pre-commit); guardar figuras importantes en `reports/figures/`.
- Un notebook por etapa, corto: carga, modelo, evaluación, exportación. Lo que se reutiliza entre notebooks vive en `src/rogii/` (`data.py`: carga, limpieza, folds y métrica; `geom.py`: modelos geométricos y sigma; `gr.py`: alineación de GR). Los notebooks lo importan con `from rogii.data import ...`; `uv sync` instala el paquete.
- Las celdas de exploración, pruebas sobre un pozo y análisis que justifican una decisión van al notebook de exploración del autor (`NN_tema_autor.ipynb`), no al notebook de etapa. En el de etapa queda la decisión escrita en una celda de texto.
- Nada de celdas de entorno (Colab, Drive, `git clone`, comprobaciones de rutas) dentro de los notebooks: las rutas son relativas y el setup es una sola celda al inicio.
- Experimentos sueltos: `NN_tema_autor.ipynb` con el número de la etapa a la que pertenecen (p. ej. `02_dip_knn_ruben.ipynb`).

Sobre el uso de IA en estos notebooks, ver la sección *Autoría y uso de IA* del README del repo.
