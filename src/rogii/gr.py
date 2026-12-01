"""Parte 3: correlación de gamma ray con prior geométrico.

`reference_curve` construye GR(TVT) de referencia por pozo (typewell + GR propio antes del PS).
`align_hmm` elige, ventana a ventana del tramo a predecir, el desplazamiento de TVT respecto
a la trayectoria base que mejor reproduce el GR observado, con un prior gaussiano (tvt_sigma)
y una penalización de suavidad entre ventanas (Viterbi sobre una malla de desplazamientos).
"""

import numpy as np
import pandas as pd


def reference_curve(hz, tw, ps, step=0.5, own_weight=0.5, smooth=3):
    """GR(TVT) de referencia en la grilla del typewell.

    own_weight: peso del GR del propio pozo (antes del PS, promediado por celda de TVT)
    donde existe; el resto lo aporta el typewell. 0 = solo typewell, 1 = solo GR propio.
    Devuelve (tvt_grid, gr_ref) sin NaN (huecos interpolados linealmente).
    """
    grid = tw["TVT"].to_numpy(float)
    ref = pd.Series(tw["GR"].to_numpy(float)).interpolate(limit_direction="both").to_numpy()
    if own_weight > 0:
        conocido = hz.iloc[:ps]
        gr = conocido["GR_clean"].to_numpy(float)
        tvt = conocido["TVT_input"].to_numpy(float)
        ok = np.isfinite(gr) & np.isfinite(tvt)
        if ok.sum() >= 10:
            celda = np.clip(np.round((tvt[ok] - grid[0]) / step).astype(int), 0, len(grid) - 1)
            suma = np.bincount(celda, weights=gr[ok], minlength=len(grid))
            cuenta = np.bincount(celda, minlength=len(grid))
            propio = np.full(len(grid), np.nan)
            propio[cuenta > 0] = suma[cuenta > 0] / cuenta[cuenta > 0]
            # rellenar huecos de 1-2 celdas dentro del rango cubierto por el pozo
            propio = pd.Series(propio).interpolate(limit=2, limit_area="inside").to_numpy()
            tiene = np.isfinite(propio)
            ref = np.where(tiene, own_weight * propio + (1 - own_weight) * ref, ref)
    if smooth and smooth > 1:
        ref = pd.Series(ref).rolling(smooth, center=True, min_periods=1).median().to_numpy()
    return grid, ref


def _zscore(x, ref_x=None):
    base = x if ref_x is None else ref_x
    m, s = np.nanmean(base), np.nanstd(base)
    return (x - m) / (s if s > 0 else 1.0)


def align_hmm(md, gr, tvt_prior, sigma_prior, ref_tvt, ref_gr, window=100.0, max_shift=75.0,
              step=0.5, w_prior=1.0, trans_scale=8.0, min_pts=20, emission="z"):
    """Desplazamiento de TVT por ventana que mejor alinea el GR observado con la referencia.

    md, gr, tvt_prior, sigma_prior: arrays del tramo a predecir (gr puede tener NaN).
    Coste por ventana t y desplazamiento d:
        emision  = media((z_gr - z_ref(tvt_prior + d))^2)  (0 si hay menos de min_pts con GR)
        prior    = w_prior * (d / sigma_t)^2
        transicion entre ventanas = ((d_t - d_{t-1}) / trans_scale)^2
    Devuelve (tvt_final, delta_por_punto, info) con info = dict(centros, deltas, n_validos).
    """
    md = np.asarray(md, float); gr = np.asarray(gr, float)
    tvt_prior = np.asarray(tvt_prior, float); sigma_prior = np.asarray(sigma_prior, float)
    deltas = np.arange(-max_shift, max_shift + step / 2, step)
    if emission == "raw":        # misma escala (Parte 1): diferencia cruda, normalizada por la std del typewell
        s = np.nanstd(ref_gr) if np.nanstd(ref_gr) > 0 else 1.0
        zref, zgr = ref_gr / s, gr / s
    else:                        # "z" y "corr": cada serie normalizada por su media y std
        zref, zgr = _zscore(ref_gr), _zscore(gr)

    n_win = max(1, int(np.ceil((md[-1] - md[0] + 1e-9) / window)))
    bordes = np.linspace(0, len(md), n_win + 1).astype(int)
    E = np.zeros((n_win, len(deltas)))
    P = np.zeros_like(E)
    centros, n_validos = np.zeros(n_win), np.zeros(n_win, int)
    for t in range(n_win):
        a, b = bordes[t], bordes[t + 1]
        centros[t] = md[a:b].mean()
        P[t] = w_prior * (deltas / max(sigma_prior[a:b].mean(), 0.5)) ** 2
        ok = np.isfinite(zgr[a:b])
        n_validos[t] = ok.sum()
        if n_validos[t] < min_pts:
            continue
        tv = tvt_prior[a:b][ok][:, None] + deltas[None, :]          # (n, K)
        pred = np.interp(tv.ravel(), ref_tvt, zref).reshape(tv.shape)
        fuera = (tv < ref_tvt[0]) | (tv > ref_tvt[-1])
        if emission == "corr":   # 1 - correlación dentro de la ventana (invariante a escala y nivel)
            x = zgr[a:b][ok]; x = (x - x.mean()) / (x.std() + 1e-9)
            pm = pred - pred.mean(axis=0); ps_ = pm.std(axis=0) + 1e-9
            E[t] = 1.0 - (x[:, None] * pm / ps_).mean(axis=0)
            E[t][fuera.any(axis=0)] = 2.0
            continue
        err = (zgr[a:b][ok][:, None] - pred) ** 2
        err[fuera] = 4.0                                               # fuera del typewell: coste alto
        E[t] = err.mean(axis=0)

    # Viterbi
    T = ((deltas[:, None] - deltas[None, :]) / trans_scale) ** 2       # (K_prev, K)
    coste = E[0] + P[0]
    camino = np.zeros((n_win, len(deltas)), int)
    for t in range(1, n_win):
        total = coste[:, None] + T                                      # (K_prev, K)
        camino[t] = total.argmin(axis=0)
        coste = total.min(axis=0) + E[t] + P[t]
    k = int(coste.argmin())
    estados = np.zeros(n_win, int)
    for t in range(n_win - 1, -1, -1):
        estados[t] = k
        k = camino[t, k]
    delta_win = deltas[estados]
    delta = np.interp(md, centros, delta_win) if n_win > 1 else np.full(len(md), delta_win[0])
    return tvt_prior + delta, delta, {"centros": centros, "deltas": delta_win, "n_validos": n_validos}


def predict_well(hz, tw, ps, prior, **params):
    """Predicción final de un pozo. `prior`: DataFrame con idx, tvt_pred, tvt_sigma (filas >= ps)."""
    ref_tvt, ref_gr = reference_curve(hz, tw, ps, own_weight=params.pop("own_weight", 0.5))
    gr_smooth = int(params.pop("gr_smooth", 1))
    fut = hz.iloc[ps:]
    gr = fut["GR_clean"]
    if gr_smooth > 1:   # mediana móvil; no rellena los huecos largos
        gr = gr.rolling(gr_smooth, center=True, min_periods=1).median().where(gr.notna())
    tvt, delta, info = align_hmm(fut["MD"].to_numpy(), gr.to_numpy(float),
                                 prior["tvt_pred"].to_numpy(), prior["tvt_sigma"].to_numpy(),
                                 ref_tvt, ref_gr, **params)
    return tvt, delta, info
