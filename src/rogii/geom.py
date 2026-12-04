"""Parte 2: trayectoria base geométrica e incertidumbre.

Dos candidatos a trayectoria base, elegidos fuera de fold en 02_modelo_geometrico.ipynb:

- `damped_trend`: TVT(PS) + pendiente local de TVT_input amortiguada con escala `tau`.
- `linear_hybrid`: recta de TVT_input + Z vs. MD sobre la fracción reciente del tramo
  conocido, anclada en el último punto, y constante TVT(PS) más allá de `cutoff` ft
  (modelo "híbrido B" de 02_remodelado_jorge.ipynb).

`predecir_lineal_geometrico` es la extrapolación lineal sin corte que se evaluó y se
descartó (38.7 ft frente a 15.9 ft de la constante); la usa 02_exploracion_jorge.ipynb.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def predecir_lineal_geometrico(datos_pozo, ps, porcentaje=0.50, continuidad=False):
    """Extrapola TVT mediante una recta ajustada a TVT_input + Z vs. MD.

    Parameters
    ----------
    datos_pozo : pandas.DataFrame
        Trayectoria completa del pozo, ordenada por MD y con índice posicional.
    ps : int
        Posición del primer registro futuro; los conocidos son iloc[:ps].
    porcentaje : float
        Fracción más reciente de los puntos conocidos válidos usada en el ajuste.
    continuidad : bool
        Si es True, desplaza la predicción para que la recta coincida con el
        último TVT_input conocido. La corrección se aplica una sola vez.

    Returns
    -------
    predicciones : pandas.Series
        TVT predicho para filas futuras con MD y Z válidos; conserva sus índices.
    pendiente, intercepto : float
        Coeficientes del ajuste de TVT_input + Z respecto a MD.
    """
    requeridas = {"MD", "Z", "TVT_input"}
    faltantes = requeridas.difference(datos_pozo.columns)
    if faltantes:
        raise KeyError(f"Faltan columnas requeridas: {sorted(faltantes)}")
    if not isinstance(ps, (int, np.integer)) or not 0 < int(ps) < len(datos_pozo):
        raise ValueError(f"PS debe ser un entero entre 1 y {len(datos_pozo)-1}; recibido: {ps}")
    if not 0 < float(porcentaje) <= 1:
        raise ValueError("porcentaje debe estar en el intervalo (0, 1].")

    conocidos = datos_pozo.iloc[:int(ps)].copy()
    futuros = datos_pozo.iloc[int(ps):].copy()
    conocidos = conocidos.dropna(subset=["MD", "Z", "TVT_input"])
    if len(conocidos) < 2:
        raise ValueError("No hay al menos dos puntos conocidos válidos para ajustar.")

    cantidad = max(2, int(np.ceil(len(conocidos) * float(porcentaje))))
    entrenamiento = conocidos.iloc[-cantidad:]
    x = pd.to_numeric(entrenamiento["MD"], errors="coerce").to_numpy(dtype=float)
    y = (pd.to_numeric(entrenamiento["TVT_input"], errors="coerce") +
         pd.to_numeric(entrenamiento["Z"], errors="coerce")).to_numpy(dtype=float)
    valido = np.isfinite(x) & np.isfinite(y)
    x, y = x[valido], y[valido]
    if len(x) < 2 or np.unique(x).size < 2:
        raise ValueError("El ajuste requiere al menos dos valores MD distintos y finitos.")

    pendiente, intercepto = np.polyfit(x, y, 1)
    mascara_futura = futuros["MD"].notna() & futuros["Z"].notna()
    futuros_validos = futuros.loc[mascara_futura]
    md_futuro = pd.to_numeric(futuros_validos["MD"], errors="coerce").to_numpy(dtype=float)
    z_futuro = pd.to_numeric(futuros_validos["Z"], errors="coerce").to_numpy(dtype=float)
    finitos = np.isfinite(md_futuro) & np.isfinite(z_futuro)
    futuros_validos = futuros_validos.iloc[np.flatnonzero(finitos)]
    pred = pendiente * md_futuro[finitos] + intercepto - z_futuro[finitos]

    if continuidad:
        # El último punto válido conocido define el ancla de continuidad.
        ultimo = conocidos.iloc[-1]
        tvt_ancla = float(ultimo["TVT_input"])
        md_ancla = float(ultimo["MD"])
        z_ancla = float(ultimo["Z"])
        pred_ancla = pendiente * md_ancla + intercepto - z_ancla
        pred = pred + (tvt_ancla - pred_ancla)

    if not np.isfinite(pred).all():
        raise ValueError("El modelo produjo predicciones no finitas.")
    return pd.Series(pred, index=futuros_validos.index, name="tvt_pred"), float(pendiente), float(intercepto)


# ---------------------------------------------------------------- trayectoria base


def damped_trend(hz, ps, nwin=100, tau=100.0):
    """Trayectoria base para el tramo posterior al PS.

    Parte del último TVT conocido y le suma la pendiente local de TVT respecto a MD
    (ajustada en las últimas `nwin` filas conocidas) amortiguada exponencialmente con
    escala `tau` ft: el desplazamiento total tiende a pendiente * tau. Con tau -> 0 es la
    predicción constante TVT = TVT(PS). Devuelve un array con una fila por punto futuro.
    """
    conocidos = hz.iloc[:ps]
    futuros = hz.iloc[ps:]
    ventana = conocidos.iloc[-max(2, int(nwin)):]
    pendiente = np.polyfit(ventana["MD"].to_numpy(float), ventana["TVT_input"].to_numpy(float), 1)[0]
    dist = futuros["MD"].to_numpy(float) - float(conocidos["MD"].iloc[-1])
    ultimo = float(conocidos["TVT_input"].iloc[-1])
    if tau <= 0:
        return np.full(len(futuros), ultimo)
    return ultimo + pendiente * tau * (1.0 - np.exp(-dist / tau))


def linear_hybrid(hz, ps, frac=0.4, cutoff=1000.0):
    """Trayectoria base híbrida: recta anclada cerca del PS, constante lejos.

    Ajusta TVT_input + Z frente a MD sobre la fracción `frac` más reciente de las filas
    conocidas válidas (mínimo 3), ancla la recta en el último punto conocido y resta Z
    en el futuro. A partir de `cutoff` ft de distancia en MD al PS la predicción pasa a
    ser la constante TVT(PS). Con cutoff = 0 es la constante; con cutoff = inf, la recta.
    """
    conocidos = hz.iloc[:ps].dropna(subset=["MD", "Z", "TVT_input"])
    futuros = hz.iloc[ps:]
    if len(conocidos) < 3:
        raise ValueError("Se necesitan al menos 3 puntos conocidos válidos.")
    ventana = conocidos.iloc[-max(3, int(np.ceil(len(conocidos) * frac))):]
    x = ventana["MD"].to_numpy(float)
    y = (ventana["TVT_input"] + ventana["Z"]).to_numpy(float)
    pendiente = np.polyfit(x, y, 1)[0] if np.unique(x).size > 1 else 0.0
    ultimo = conocidos.iloc[-1]
    md_futuro = futuros["MD"].to_numpy(float)
    dist = md_futuro - float(ultimo["MD"])
    tvt_z = float(ultimo["TVT_input"] + ultimo["Z"]) + pendiente * dist
    recta = tvt_z - futuros["Z"].to_numpy(float)
    constante = float(ultimo["TVT_input"])
    return np.where(dist < cutoff, recta, constante)


MODELOS = {"damped": damped_trend, "hybrid": linear_hybrid}


def predict_wells(wells_df, horizontal_dir, modelo="damped", **params):
    """Aplica un modelo de `MODELOS` a cada pozo de `wells_df` (columnas well, ps, n).

    `params` son los del modelo: (nwin, tau) para "damped", (frac, cutoff) para "hybrid".
    Devuelve un DataFrame well, idx, dist, tvt_pred (dist = MD - MD del último punto conocido).
    """
    fn = MODELOS[modelo] if isinstance(modelo, str) else modelo
    partes = []
    for r in wells_df.itertuples():
        hz = pd.read_parquet(Path(horizontal_dir) / f"{r.well}.parquet")
        ps, n = int(r.ps), int(r.n)
        if len(hz) != n:
            raise ValueError(f"{r.well}: {len(hz)} filas, se esperaban {n}")
        md = hz["MD"].to_numpy(float)
        partes.append(pd.DataFrame({"well": r.well, "idx": np.arange(ps, n),
                                    "dist": md[ps:] - md[ps - 1],
                                    "tvt_pred": fn(hz, ps, **params)}))
    return pd.concat(partes, ignore_index=True)


# ---------------------------------------------------------------- incertidumbre


def sigma_curve(dist, err, step=250.0):
    """RMSE del error por tramos de `step` ft de distancia al PS, forzado a no decrecer.

    Devuelve un DataFrame dist_max, sigma; `sigma_at` lo interpola.
    """
    tramo = np.floor(np.asarray(dist) / step) * step + step
    tabla = (pd.DataFrame({"dist_max": tramo, "se": np.asarray(err) ** 2})
             .groupby("dist_max")["se"].agg(n="size", sigma="mean").reset_index())
    tabla["sigma"] = np.maximum.accumulate(np.sqrt(tabla["sigma"]))
    return tabla


def sigma_at(curva, dist):
    """Sigma interpolada (lineal) a cada distancia; constante fuera del rango."""
    return np.interp(np.asarray(dist, float), curva["dist_max"].to_numpy(float) - 0.5 * np.diff(
        np.concatenate([[0.0], curva["dist_max"].to_numpy(float)])), curva["sigma"].to_numpy(float))
