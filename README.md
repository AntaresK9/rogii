# ROGII - Wellbore Geology Prediction

Repositorio del equipo para la competencia de Kaggle
[ROGII - Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction).

- **Objetivo**: predecir la geología (TVT, *True Vertical Thickness*) a lo largo de la sección final de pozos horizontales.
- **Métrica**: RMSE.

## Estructura

```
.
├── data/
│   ├── raw/          # datos de Kaggle tal cual (ignorado por git)
│   ├── processed/    # datos transformados / features (ignorado)
│   └── external/     # datos externos (ignorado)
├── notebooks/        # un notebook por etapa (ver notebooks/README.md)
├── src/rogii/        # código compartido entre notebooks (carga, folds, métrica, modelos)
├── models/           # modelos entrenados (ignorado)
├── submissions/      # csv de submissions (ignorado)
├── reports/figures/  # figuras para compartir (ignorado)
├── scripts/          # descarga de datos y submit
├── pyproject.toml    # dependencias (uv)
└── Makefile          # atajos
```

## Setup

Requisitos: [uv](https://docs.astral.sh/uv/) y una cuenta de Kaggle.

```bash
git clone git@github.com:rubenxrb/rogii.git && cd rogii
make setup            # crea .venv, instala deps y hooks de pre-commit
```

Credenciales de Kaggle (una de las dos opciones):

1. OAuth (recomendado): `uv run kaggle auth login` y seguir el flujo en el navegador.
2. Token: generarlo en *Kaggle > Settings > API*, copiar `.env.example` a `.env` y llenar `KAGGLE_API_TOKEN`.

Aceptar las reglas de la competencia en la web de Kaggle antes de descargar.

```bash
make data             # descarga a data/raw/
make lab              # abre JupyterLab
make kernel           # (opcional) registra el kernel para VSCode
```

## Flujo de trabajo

- Código en notebooks dentro de `notebooks/` siguiendo la convención de `notebooks/README.md`; las funciones compartidas van en `src/rogii/`.
- Los outputs de los notebooks se eliminan automáticamente al commitear (nbstripout), así los diffs quedan limpios.
- Submissions: `make submit FILE=submissions/archivo.csv MSG="descripción"`.
- Una rama por persona/experimento; PRs a `main`.

## Comandos útiles

| Comando        | Qué hace                                  |
|----------------|-------------------------------------------|
| `make setup`   | instala dependencias y hooks              |
| `make data`    | descarga los datos de la competencia      |
| `make lab`     | abre JupyterLab con el entorno del repo   |
| `make hooks`   | corre pre-commit sobre todos los archivos |
| `make submit`  | sube una submission a Kaggle              |

## Autoría y uso de IA

El proyecto es del equipo: Jose Angel Morales Nuñez (Parte 1), Jorge Ogarrio León (Parte 2) y Ruben Romero (setup, Parte 3 e integración). Durante el desarrollo se utilizó Claude Code (Anthropic) como asistente: limpieza y reestructuración de los notebooks, extracción de funciones a `src/rogii/`, la trayectoria base de la Parte 2, la alineación por HMM de la Parte 3 y la redacción de parte de la documentación. Todo el código fue revisado y ejecutado por el equipo, y la autoría de los commits corresponde únicamente a sus integrantes.
