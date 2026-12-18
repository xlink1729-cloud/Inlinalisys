"""
IncliAnalysis Suite
Procesamiento de inclinómetros instalados en presa:
  - Cadenas IPI MEMS registradas con datalogger RST DT2485 (CSV)
  - Sonda manual RST Digital Vertical Inclinometer (CSV exportado desde la app del celular)

Ejecutar con:  streamlit run incli_app.py
"""

import io
import json
import re
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DIAS_POR_MES = 30.4375
# Cambiar este número cuando cambien los lectores: invalida la caché de Streamlit
VERSION_LECTORES = 6
CODIGOS_FALLA = (0.999998,)
PALETA = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2",
          "#7f7f7f", "#bcbd22", "#17becf", "#ff7f0e"]
COLOR_ACTUAL = "#d62728"

# Conversión de las unidades de la sonda a sin(θ)
UNIDADES_SONDA = {
    "sin θ": 1.0,
    "sin θ × 25,000 (unidades Digitilt)": 1 / 25000,
    "sin θ × 20,000": 1 / 20000,
    "Grados (°)": None,
}


class FaltaMapeo(Exception):
    """No se reconocieron automáticamente las columnas de la sonda."""

    def __init__(self, columnas):
        super().__init__("No se reconocieron las columnas")
        self.columnas = columnas


# =========================================================
# UTILIDADES DE LECTURA
# =========================================================
def _decodificar(raw: bytes) -> list:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore").splitlines()


def _separador(linea: str) -> str:
    conteo = {",": linea.count(","), ";": linea.count(";"), "\t": linea.count("\t")}
    sep = max(conteo, key=conteo.get)
    return sep if conteo[sep] > 0 else ","


def _tokens(linea: str, sep: str) -> list:
    return [t.strip().strip('"').strip() for t in linea.split(sep)]


def _es_num(s: str) -> bool:
    try:
        float(str(s).replace(",", "."))
        return True
    except ValueError:
        return False


def _leer_tabla(lineas, idx, sep) -> pd.DataFrame:
    df = pd.read_csv(
        io.StringIO("\n".join(lineas[idx:])),
        sep=sep,
        engine="python",
        skipinitialspace=True,
        decimal="," if sep == ";" else ".",
    )
    df.columns = [str(c).strip().strip('"').strip() for c in df.columns]
    return df


def _parse_fechas(serie, dayfirst):
    try:
        return pd.to_datetime(serie, errors="coerce", dayfirst=dayfirst, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(serie, errors="coerce", dayfirst=dayfirst)


def _nanmean(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=axis)


# =========================================================
# LECTOR 1: DATALOGGER RST DT2485 (CADENAS IPI)
# =========================================================
ETIQUETAS_INFO = ("Serial", "MB Addr", "TR", "SR", "Null", "Decode", "Retry#", "RetryValid")
RE_EJE = re.compile(r"(?:axis|eje)\s*[_\-]?\s*([ab])\s*[_\-]?\s*(\d+)", re.I)
RE_TEMP = re.compile(r"(?:temp\w*|therm\w*)\s*[_\-]?\s*(\d+)", re.I)


def leer_dt2485(raw: bytes, dayfirst: bool) -> dict:
    lineas = _decodificar(raw)
    idx = next((i for i, l in enumerate(lineas[:300]) if RE_EJE.search(l)), None)
    if idx is None:
        raise ValueError(
            "No se encontraron columnas tipo 'Axis A 1', 'Axis B 1'… en el archivo del DT2485."
        )
    sep = _separador(lineas[idx])
    df = _leer_tabla(lineas, idx, sep)

    col_t = next((c for c in df.columns if re.search(r"time|fecha|date", c, re.I)), None)
    if col_t is None:
        raise ValueError("No se encontró la columna de fecha/hora (TIMESTAMP).")

    ejes_a, ejes_b, temps = {}, {}, {}
    for c in df.columns:
        m = RE_EJE.search(c)
        if m:
            (ejes_a if m.group(1).upper() == "A" else ejes_b)[int(m.group(2))] = c
            continue
        m = RE_TEMP.search(c)
        if m:
            temps[int(m.group(1))] = c

    # Datos generales del datalogger (encabezado)
    logger = {}
    for l in lineas[:idx]:
        tk = [x for x in _tokens(l, ",") if x != ""]
        if not tk:
            continue
        if tk[0] == "Serial Number" and len(tk) > 1:
            logger["serie"] = tk[1]
        elif tk[0] == "Current Interval" and len(tk) > 1:
            try:
                h, m, sg = (int(x) for x in tk[1].split(":"))
                logger["intervalo_min"] = h * 60 + m + sg / 60
            except ValueError:
                pass
        elif tk[0] == "Start Time" and len(tk) > 2:
            logger["inicio"] = pd.to_datetime(f"{tk[1]} {tk[2]}", errors="coerce")
        for x in tk:
            m = re.fullmatch(r"(WD|PO|EXT|BO|SW|PDI)\s+(\d+)", x)
            if m:
                logger[m.group(1)] = int(m.group(2))
            m = re.fullmatch(r"Bat Type\s+(\S+)", x)
            if m:
                logger["bateria_tipo"] = m.group(1)

    # Hora del logger al descargar (encabezado "Current Time" / "Logger Time"): límite superior
    limite = pd.Timestamp.now() + pd.Timedelta(days=1)
    for l in lineas[:idx]:
        tk = _tokens(l, ",")
        for i, tok in enumerate(tk[:-2]):
            if tok in ("Current Time", "Logger Time"):
                tl = pd.to_datetime(f"{tk[i + 1]} {tk[i + 2]}", errors="coerce")
                if pd.notna(tl):
                    limite = min(limite, tl + pd.Timedelta(days=1))

    t = _parse_fechas(df[col_t], dayfirst)
    validas = t.notna()
    reloj_malo = validas & (t > limite)   # saltos del reloj del logger (p. ej. fechas en 2040)
    df = df.loc[validas & ~reloj_malo].copy()
    df["_t"] = t[validas & ~reloj_malo]
    df = df.sort_values("_t").drop_duplicates("_t", keep="last")

    nodos = sorted(ejes_a)

    # Filas de información de cada sensor bajo el encabezado (Serial, MB Addr, TR, SR, Null...)
    columnas = list(df.columns)
    pos = [columnas.index(ejes_a[n]) for n in nodos]
    info = {}
    for l in lineas[idx + 1: idx + 40]:
        tk = _tokens(l, sep)
        if tk and tk[0] in ETIQUETAS_INFO:
            info[tk[0]] = [tk[p] if p < len(tk) else "" for p in pos]
    col_bat = next((c for c in df.columns if re.search(r"batt", c, re.I)), None)
    col_rec = next((c for c in df.columns if c.strip().upper() == "RECORD"), None)

    def matriz(mapa):
        cols = []
        for n in nodos:
            if n in mapa:
                cols.append(pd.to_numeric(df[mapa[n]], errors="coerce").to_numpy(float))
            else:
                cols.append(np.full(len(df), np.nan))
        return np.column_stack(cols)

    uniaxial = len(ejes_b) == 0
    A = matriz(ejes_a)
    temp = matriz(temps) if temps else None
    if temp is not None:
        # Cuando el sensor falla, el DT2485 registra 0.00 °C: no es una temperatura real
        falla = np.zeros_like(A, dtype=bool)
        for cod in CODIGOS_FALLA:
            falla |= np.isclose(np.abs(A), cod, atol=5e-7)
        temp[falla | (temp == 0)] = np.nan
    return {
        "tiempos": pd.DatetimeIndex(df["_t"]),
        "A": A,
        "B": np.zeros((len(df), len(nodos))) if uniaxial else matriz(ejes_b),
        "temp": temp,
        "nodos": nodos,
        "uniaxial": uniaxial,
        "filas_sin_fecha": int((~validas).sum()),
        "filas_reloj_malo": int(reloj_malo.sum()),
        "info_sensores": pd.DataFrame(info, index=nodos) if info else None,
        "logger": logger,
        "record": (pd.to_numeric(df[col_rec], errors="coerce").to_numpy(float) if col_rec else None),
        "bateria": (pd.to_numeric(df[col_bat], errors="coerce").to_numpy(float)
                    if col_bat else None),
    }


def limpiar(mat, umbral, filtrar_picos, k=6.0, piso=0.0005):
    """Descarta lecturas fuera de rango, códigos de falla y (opcional) picos aislados.
    Interpola en el TIEMPO (cada sensor por separado), máximo 2 lecturas seguidas."""
    m = mat.astype(float).copy()
    malas = ~np.isfinite(m) | (np.abs(m) > umbral)
    for cod in CODIGOS_FALLA:
        malas |= np.isclose(np.abs(m), cod, atol=5e-7)
    m[malas] = np.nan

    picos = np.zeros_like(malas)
    if filtrar_picos and m.shape[0] >= 5:
        med = pd.DataFrame(m).rolling(5, center=True, min_periods=3).median().to_numpy()
        resid = m - med
        mad = np.nan_to_num(np.nanmedian(np.abs(resid), axis=0))
        lim = np.maximum(k * 1.4826 * mad, piso)
        with np.errstate(invalid="ignore"):
            picos = np.abs(resid) > lim
        m[picos] = np.nan

    m = pd.DataFrame(m).interpolate(axis=0, limit=2, limit_area="inside").to_numpy()
    return m, malas.sum(axis=0), picos.sum(axis=0)


# =========================================================
# LECTOR 2: SONDA MANUAL RST (CSV DE LA APP DEL CELULAR)
# =========================================================
def _norm(s) -> str:
    return re.sub(r"[^a-z0-9+\-]", "", str(s).strip().lower())


def _clasificar_col_sonda(nombre):
    n = _norm(nombre)
    if not n:
        return None
    if "depth" in n or "prof" in n:
        return "prof"
    if any(k in n for k in ("check", "sum", "dif", "delta")):
        return None
    for eje in "ab":
        if n.endswith(eje + "180") or n.endswith(eje + "-"):
            return eje.upper() + "180"
        if n.endswith(eje + "0") or n.endswith(eje + "+"):
            return eje.upper() + "0"
    return None


def _encabezado_sonda(lineas):
    """Busca la fila de encabezados: debe tener profundidad, A0 y A180."""
    for i, l in enumerate(lineas[:300]):
        sep = _separador(l)
        clases = {_clasificar_col_sonda(t) for t in _tokens(l, sep)}
        if {"prof", "A0", "A180"} <= clases:
            return i, sep, True
    # Respaldo: primera fila de texto seguida de una fila numérica
    for i in range(min(len(lineas) - 1, 300)):
        sep = _separador(lineas[i])
        tk, sig = _tokens(lineas[i], sep), _tokens(lineas[i + 1], sep)
        if len(tk) >= 3 and len(sig) >= 3:
            if sum(not _es_num(t) for t in tk) >= 0.6 * len(tk) and \
               sum(_es_num(t) for t in sig) >= 0.6 * len(sig):
                return i, sep, False
    return 0, ",", False


def _metadatos(lineas, sep):
    meta = {}
    for l in lineas:
        tk = [t for t in _tokens(l, sep) if t != ""]
        if len(tk) == 1 and ":" in tk[0]:
            k, v = tk[0].split(":", 1)
            tk = [k, v.strip()]
        if len(tk) >= 2:
            meta[tk[0].rstrip(":").strip()] = tk[1]
    return meta


def _fecha_de_nombre(nombre):
    m = re.search(r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})", nombre)
    if m:
        return pd.to_datetime(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", errors="coerce")
    m = re.search(r"(\d{2})[-_.](\d{2})[-_.](20\d{2})", nombre)
    if m:
        return pd.to_datetime(f"{m.group(3)}-{m.group(2)}-{m.group(1)}", errors="coerce")
    return pd.NaT


def leer_sonda(raw: bytes, nombre: str, dayfirst: bool, mapeo_json: str = "") -> dict:
    lineas = _decodificar(raw)
    mapeo = json.loads(mapeo_json) if mapeo_json else None

    idx, sep, auto = _encabezado_sonda(lineas)
    df = _leer_tabla(lineas, idx, sep)

    cols = {}
    if auto:
        for c in df.columns:
            clase = _clasificar_col_sonda(c)
            if clase and clase not in cols:
                cols[clase] = c
    elif mapeo and all(mapeo.get(k) in df.columns for k in ("prof", "A0", "A180")):
        cols = {k: v for k, v in mapeo.items() if v and v in df.columns}
    else:
        raise FaltaMapeo(list(df.columns))

    num = lambda k: (pd.to_numeric(df[cols[k]], errors="coerce").to_numpy(float)
                     if k in cols else np.full(len(df), np.nan))
    tabla = pd.DataFrame({k: num(k) for k in ("prof", "A0", "A180", "B0", "B180")})
    tabla = tabla.dropna(subset=["prof"]).dropna(subset=["A0", "A180"], how="all")
    tabla = tabla.sort_values("prof").drop_duplicates("prof")

    meta = _metadatos(lineas[:idx], sep)
    pozo, fecha_txt, hora_txt = None, None, None
    for k, v in meta.items():
        kl = k.lower()
        if pozo is None and re.search(r"bore|hole|pozo|sondeo|incl|name|nombre", kl) \
                and "file" not in kl:
            pozo = v
        elif fecha_txt is None and re.search(r"date|fecha", kl):
            fecha_txt = v
        elif hora_txt is None and re.search(r"^time|hora", kl):
            hora_txt = v
    fecha = pd.NaT
    if fecha_txt:
        texto = f"{fecha_txt} {hora_txt}" if hora_txt and ":" not in fecha_txt else fecha_txt
        fecha = pd.to_datetime(texto, errors="coerce", dayfirst=dayfirst)
    if pd.isna(fecha):
        fecha = _fecha_de_nombre(nombre)

    return {
        "archivo": nombre,
        "pozo": pozo or re.sub(r"\.csv$", "", nombre, flags=re.I),
        "fecha": fecha,
        "tabla": tabla,
        "tiene_b": bool(tabla[["B0", "B180"]].notna().any().all()),
        "meta": meta,
    }


def a_seno(x, unidad):
    f = UNIDADES_SONDA[unidad]
    return np.sin(np.radians(x)) if f is None else x * f


def armar_sonda(lecturas, unidad, L):
    """Convierte varias lecturas de sonda en matrices (tiempo × profundidad)."""
    profs = np.unique(np.round(np.concatenate([l["tabla"]["prof"].to_numpy() for l in lecturas]), 3))
    T, S = len(lecturas), len(profs)
    A, B, CA, CB = (np.full((T, S), np.nan) for _ in range(4))
    for t, lec in enumerate(lecturas):
        tb = lec["tabla"]
        pos = np.searchsorted(profs, np.round(tb["prof"].to_numpy(), 3))
        a0, a180 = tb["A0"].to_numpy(), tb["A180"].to_numpy()
        b0, b180 = tb["B0"].to_numpy(), tb["B180"].to_numpy()
        # Lectura combinada (cancela el offset de la sonda) y checksum
        A[t, pos] = (a_seno(a0, unidad) - a_seno(a180, unidad)) / 2
        B[t, pos] = (a_seno(b0, unidad) - a_seno(b180, unidad)) / 2
        CA[t, pos] = a0 + a180
        CB[t, pos] = b0 + b180
    uniaxial = np.all(np.isnan(B))
    if uniaxial:
        B = np.zeros_like(A)
    return {
        "fuente": "Sonda manual RST",
        "tiempos": pd.DatetimeIndex([l["fecha"] for l in lecturas]),
        "A": A, "B": B, "CA": CA, "CB": CB, "temp": None,
        "tops": profs, "L": np.full(S, L), "bottoms": profs + L,
        "etiquetas": [f"{p:.2f} m" for p in profs],
        "archivos": [l["archivo"] for l in lecturas],
        "uniaxial": uniaxial,
    }


# =========================================================
# MOTOR DE CÁLCULO (COMÚN PARA IPI Y SONDA)
# =========================================================
def acumulado(dsin, L, propagar_nan=False):
    """dsin: (..., S) de arriba hacia abajo; L: (S,) en m.
    Devuelve (..., S+1) en mm: desplazamiento en la parte superior de cada tramo
    y, al final, el fondo (base fija = 0).
    propagar_nan=False: un tramo sin dato cuenta como 0 (se avisa al usuario).
    propagar_nan=True: los puntos por encima de un tramo sin dato quedan sin valor
    (para series de tiempo y velocidad, así no aparecen saltos falsos)."""
    inc = (dsin if propagar_nan else np.nan_to_num(dsin)) * L * 1000.0
    cum = np.flip(np.cumsum(np.flip(inc, axis=-1), axis=-1), axis=-1)
    return np.concatenate([cum, np.zeros(cum.shape[:-1] + (1,))], axis=-1)


def corregir_bias(dsin, tops, z_estable):
    """Bias shift: resta a cada lectura el cambio promedio en la zona estable (prof >= z)."""
    zona = tops >= z_estable
    if not zona.any():
        return dsin, np.zeros(dsin.shape[:-1])
    bias = np.nan_to_num(np.asarray(_nanmean(dsin[..., zona], axis=-1)))
    return dsin - bias[..., None], bias


def recortar(cj, zmax):
    """Evalúa solo hasta zmax: el fondo del último tramo incluido se toma como base fija."""
    if not zmax or zmax <= 0:
        return cj
    keep = cj["bottoms"] <= zmax + 1e-6
    if not keep.any():
        return None
    out = dict(cj)
    for k in ("A", "B", "CA", "CB", "temp"):
        if out.get(k) is not None:
            out[k] = out[k][:, keep]
    for k in ("tops", "bottoms", "L"):
        out[k] = out[k][keep]
    out["etiquetas"] = [e for e, kp in zip(cj["etiquetas"], keep) if kp]
    if "qc" in out:
        out["qc"] = out["qc"].loc[keep].reset_index(drop=True)
    return out


def procesar(cj, idx_base, idx_act, z_bias=None):
    A, B, L, tops = cj["A"], cj["B"], cj["L"], cj["tops"]
    baseA, baseB = _nanmean(A[idx_base], 0), _nanmean(B[idx_base], 0)
    actA, actB = _nanmean(A[idx_act], 0), _nanmean(B[idx_act], 0)
    dA_all, dB_all = A - baseA, B - baseB
    dA, dB = actA - baseA, actB - baseB
    biasA_all = biasB_all = None
    if z_bias is not None:
        dA_all, biasA_all = corregir_bias(dA_all, tops, z_bias)
        dB_all, biasB_all = corregir_bias(dB_all, tops, z_bias)
        dA, _ = corregir_bias(dA, tops, z_bias)
        dB, _ = corregir_bias(dB, tops, z_bias)
    # Tramos sin dato en la base o en la actual (sensor muerto): se toman como 0 en TODA la serie,
    # igual que en el perfil, para que la serie de tiempo y la velocidad sean coherentes con él.
    muertos = np.isnan(dA) | np.isnan(dB)
    dA_all = dA_all.copy(); dB_all = dB_all.copy()
    dA_all[:, muertos] = 0.0
    dB_all[:, muertos] = 0.0
    t = cj["tiempos"]
    return {
        "dA": dA, "dB": dB,
        "incA": np.nan_to_num(dA) * L * 1000, "incB": np.nan_to_num(dB) * L * 1000,
        "cumA": acumulado(dA, L), "cumB": acumulado(dB, L),
        "cumA_all": acumulado(dA_all, L, True), "cumB_all": acumulado(dB_all, L, True),
        "absA": acumulado(actA, L), "absB": acumulado(actB, L),
        "actA": actA, "actB": actB,
        "faltantes": np.isnan(dA) | np.isnan(dB),
        "biasA_all": biasA_all, "biasB_all": biasB_all,
        "t_base": t[idx_base].mean(), "t_act": t[idx_act].mean(), "t_fin": t[idx_act].max(),
        "prof": np.append(tops, cj["bottoms"][-1]),
    }


def velocidad(tiempos, serie, t_fin, ventana_dias):
    """Pendiente por mínimos cuadrados (mm/mes) de las lecturas dentro de la ventana."""
    t = np.asarray((tiempos - t_fin) / pd.Timedelta(days=1), dtype=float)
    sel = (t <= 1e-9) & (t >= -ventana_dias)
    x, y = t[sel], serie[sel]
    ok = np.isfinite(y)                      # cada profundidad usa solo sus lecturas válidas
    n = ok.sum(axis=0)
    if n.max(initial=0) < 2:
        return None, int(sel.sum())
    w = ok.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = (w * x[:, None]).sum(0) / n
        ym = np.where(ok, y, 0).sum(0) / n
        dx = np.where(ok, x[:, None] - xm, 0)
        pend = (dx * np.where(ok, y - ym, 0)).sum(0) / (dx ** 2).sum(0)
    pend[n < 2] = np.nan
    return pend * DIAS_POR_MES, int(sel.sum())


def rotar(a, b, az_grados):
    """A/B -> Norte/Este. Convención: B+ a 90° en sentido horario de A+ (vista en planta)."""
    az = np.radians(az_grados)
    return a * np.cos(az) - b * np.sin(az), a * np.sin(az) + b * np.cos(az)


def direccion(n, e):
    return (np.degrees(np.arctan2(e, n)) + 360) % 360


def rumbo(grados):
    nombres = ["Norte", "Noreste", "Este", "Sureste", "Sur", "Suroeste", "Oeste", "Noroeste"]
    return nombres[int(((grados + 22.5) % 360) // 45)]


def _ruido(tiempos, serie, t_fin, dias):
    """Dispersión (desv. estándar) de la serie alrededor de su tendencia lineal en la ventana."""
    t = np.asarray((tiempos - t_fin) / pd.Timedelta(days=1), dtype=float)
    sel = (t <= 1e-9) & (t >= -dias) & np.isfinite(serie)
    if sel.sum() < 10:
        return None
    x, y = t[sel], serie[sel]
    p = np.polyfit(x, y, 1)
    return float(np.std(y - np.polyval(p, x)))


def interpretar(cj, r, vA, vB, cfg, az, es_sonda):
    """Genera la interpretación en lenguaje claro. Devuelve nivel, titular, hallazgos y recomendaciones."""
    prof, L = r["prof"], cj["L"]
    resul = np.hypot(r["cumA"], r["cumB"])
    k = int(np.argmax(resul))
    n, e = rotar(r["cumA"], r["cumB"], az)
    tiempos, t_fin = cj["tiempos"], r["t_fin"]
    dias = (r["t_act"] - r["t_base"]) / pd.Timedelta(days=1)
    hallazgos, recom = [], []

    # --- 1. ¿El movimiento es mayor que la incertidumbre de la medición? ---
    ruidoA = _ruido(tiempos, r["cumA_all"][:, 0], t_fin, max(cfg["ventana"], 30))
    ruidoB = _ruido(tiempos, r["cumB_all"][:, 0], t_fin, max(cfg["ventana"], 30))
    ruido = np.hypot(ruidoA or 0, ruidoB or 0) if ruidoA is not None else None
    umbral = max(cfg["min_sig"], 3 * ruido) if ruido else cfg["min_sig"]
    significativo = resul[k] >= umbral
    txt_ruido = (f" La dispersión normal de las lecturas (ruido) es de ±{ruido:.2f} mm."
                 if ruido else "")
    if significativo:
        hallazgos.append(
            f"**Hay desplazamiento medible:** {resul[k]:.2f} mm a {prof[k]:.2f} m de profundidad "
            f"entre {_fmt(r['t_base'])} y {_fmt(r['t_act'])} ({dias:.0f} días). "
            f"Supera el mínimo significativo de {umbral:.2f} mm.{txt_ruido}")
    else:
        hallazgos.append(
            f"**No hay desplazamiento significativo.** El máximo es {resul[k]:.2f} mm (a {prof[k]:.2f} m), "
            f"menor que el mínimo significativo de {umbral:.2f} mm, así que está dentro de la "
            f"precisión de la medición.{txt_ruido}")

    # --- 2. ¿Dónde se concentra? (forma del perfil) ---
    incR = np.hypot(r["incA"], r["incB"])
    patron = "ninguno"
    if significativo and incR.sum() > 0:
        orden = np.argsort(incR)[::-1]
        part2 = incR[orden[:2]].sum() / incR.sum()
        sup = cj["tops"] < 3.0
        part_sup = incR[sup].sum() / incR.sum()
        if part2 >= 0.6 and incR[orden[0]] >= umbral / 2:
            patron = "concentrado"
            sel = np.sort(orden[:2]) if incR[orden[1]] >= 0.3 * incR[orden[0]] else orden[:1]
            z1, z2 = cj["tops"][sel].min(), cj["bottoms"][sel].max()
            hallazgos.append(
                f"**El movimiento se concentra entre {z1:.2f} y {z2:.2f} m** ({part2 * 100:.0f} % del "
                "movimiento en uno o dos tramos). Este patrón es típico de una **zona de cortante o "
                "superficie de deslizamiento**: el terreno de arriba se desplaza sobre el de abajo.")
            recom.append(f"Vigilar especialmente la profundidad {z1:.1f}–{z2:.1f} m y relacionarla con "
                         "la estratigrafía del sondeo (contacto entre materiales, nivel freático).")
        elif part_sup >= 0.6:
            patron = "superficial"
            hallazgos.append(
                f"**El movimiento está en los primeros 3 m** ({part_sup * 100:.0f} % del total). Suele "
                "deberse al brocal, a cambios de temperatura y humedad cerca de la superficie o a un "
                "asentamiento local, más que a un deslizamiento profundo.")
            recom.append("Revisar el estado del brocal y la protección del pozo.")
        else:
            patron = "distribuido"
            hallazgos.append(
                "**El movimiento está repartido a lo largo del pozo**, sin una profundidad dominante. "
                "Indica una deformación gradual del terreno o una inclinación del conjunto, no un "
                "plano de deslizamiento definido.")

    # --- 3. ¿Hacia dónde? ---
    if significativo:
        d = direccion(n[k], e[k])
        txt = f"**Dirección del movimiento:** hacia el {rumbo(d)} ({int(round(d)) % 360}°)"
        if cfg.get("az_abajo") is not None:
            dif = abs((d - cfg["az_abajo"] + 180) % 360 - 180)
            if dif <= 45:
                txt += ", es decir **hacia aguas abajo**"
                recom.append("El movimiento va hacia aguas abajo: compararlo con niveles del embalse "
                             "y piezometría para ver si responde a la carga de agua.")
            elif dif >= 135:
                txt += ", es decir **hacia aguas arriba**"
            else:
                txt += ", es decir **hacia una de las márgenes (lateral)**"
        hallazgos.append(txt + ".")

    # --- 4. ¿Qué tan rápido y se está acelerando? ---
    nivel_vel = "sin dato"
    vR_todos = np.hypot(vA, vB) if vA is not None else None
    if vR_todos is not None:
        vR_todos = vR_todos.copy()
        vR_todos[-1] = np.nan          # el fondo es la base fija: siempre 0
    if vR_todos is not None and not np.isfinite(vR_todos[k]) and np.isfinite(vR_todos).any():
        # El punto de máximo desplazamiento no tiene datos recientes completos: usar el de mayor velocidad
        k = int(np.nanargmax(vR_todos))
    # Días con datos válidos dentro de la ventana: con muy pocos, la pendiente no es confiable
    t_rel = np.asarray((tiempos - t_fin) / pd.Timedelta(days=1), dtype=float)
    en_v = (t_rel <= 1e-9) & (t_rel >= -cfg["ventana"]) & np.isfinite(r["cumA_all"][:, k])
    cobertura = (t_rel[en_v].max() - t_rel[en_v].min()) if en_v.sum() >= 2 else 0.0
    if vR_todos is not None and np.isfinite(vR_todos[k]) and cobertura < 0.5 * cfg["ventana"]:
        hallazgos.append(f"**No se puede estimar la velocidad reciente:** en los últimos {cfg['ventana']} "
                         f"días solo hay {cobertura:.0f} días con datos válidos.")
        vR_todos = None
    if vR_todos is not None and np.isfinite(vR_todos[k]):
        v_act = float(vR_todos[k])
        vA0, _ = velocidad(tiempos, r["cumA_all"], t_fin - pd.Timedelta(days=cfg["ventana"]),
                           cfg["ventana"])
        vB0, _ = velocidad(tiempos, r["cumB_all"], t_fin - pd.Timedelta(days=cfg["ventana"]),
                           cfg["ventana"])
        v_ant = float(np.hypot(vA0[k], vB0[k])) if vA0 is not None and np.isfinite(vA0[k]) else None
        if v_act < cfg["u_verde"]:
            nivel_vel = "verde"
        elif v_act <= cfg["u_rojo"]:
            nivel_vel = "amarillo"
        else:
            nivel_vel = "rojo"
        txt = (f"**Velocidad reciente:** {v_act:.2f} mm/mes a {prof[k]:.2f} m "
               f"(últimos {cfg['ventana']} días) → semáforo **{nivel_vel.upper()}**")
        if v_ant is not None:
            if v_act > 1.5 * v_ant and v_act - v_ant > 0.5 * cfg["u_verde"]:
                txt += f". **Se está acelerando**: en los {cfg['ventana']} días anteriores era {v_ant:.2f} mm/mes"
                recom.append("Aumentar la frecuencia de lectura y avisar al especialista geotécnico: "
                             "una aceleración es más importante que el valor acumulado.")
            elif v_ant > 1.5 * v_act and v_ant - v_act > 0.5 * cfg["u_verde"]:
                txt += f". Se está frenando (antes era {v_ant:.2f} mm/mes)"
            else:
                txt += f". Ritmo similar al periodo anterior ({v_ant:.2f} mm/mes)"
        hallazgos.append(txt + ".")
        if nivel_vel == "rojo":
            recom.append("Velocidad en rojo: notificar de inmediato al especialista geotécnico.")
        elif nivel_vel == "amarillo":
            recom.append("Velocidad en amarillo: aumentar la frecuencia de revisión de los datos.")

    # --- 5. ¿Es efecto de la temperatura? (solo IPI) ---
    if cj.get("temp") is not None:
        temp_media = _nanmean(cj["temp"], axis=1)
        dfc = pd.DataFrame({"d": r["cumA_all"][:, 0], "t": temp_media}, index=tiempos)
        dfc = dfc[dfc.index >= r["t_base"]].resample("D").mean().dropna()
        if len(dfc) >= 20 and dfc["t"].std() > 0:
            rc = dfc["d"].corr(dfc["t"])
            if abs(rc) >= 0.7:
                hallazgos.append(
                    f"**Las lecturas siguen a la temperatura** (correlación {rc:+.2f}). Parte de la "
                    "variación es efecto térmico sobre los sensores MEMS, no movimiento del terreno; "
                    "las subidas y bajadas por temporada no deben interpretarse como deformación.")
                recom.append("Comparar siempre lecturas de la misma época del año (o promedios largos) "
                             "para separar el efecto térmico de una tendencia real.")

    # --- 6. Cambios bruscos entre la base y la lectura actual ---
    ev_medio = [ev for ev in cj.get("eventos", [])
                if ev["hasta"] > r["t_base"] and ev["desde"] < r["t_act"]]
    for ev in ev_medio:
        hallazgos.insert(0, "**⚡ Entre la base y la lectura actual hay un cambio brusco simultáneo** "
                            + _texto_evento(ev, cj["etiquetas"], float(np.median(L))) + ". Un cambio así "
                            "casi siempre es una intervención en el equipo (cadena levantada, movida o "
                            "reconectada); el desplazamiento calculado **no debe tomarse como movimiento "
                            "del terreno** hasta confirmarlo en campo.")
    if ev_medio:
        recom.insert(0, "Revisar la bitácora: ¿hubo mantenimiento, cambio de batería o manipulación de la "
                        f"cadena el {_fmt(ev_medio[-1]['hasta'])[:10]}? Si fue así, elegir una lectura BASE "
                        "posterior a ese cambio. Si nadie intervino, inspeccionar el pozo de inmediato.")

    # --- 7. Confiabilidad de los datos ---
    if r["faltantes"].any():
        falt = [cj["etiquetas"][i] for i in np.where(r["faltantes"])[0]]
        hallazgos.append(f"**Datos incompletos:** sin lectura en {', '.join(falt)}. El acumulado por "
                         "encima de esos tramos puede estar subestimado.")
    if not es_sonda and "qc" in cj:
        malos = cj["qc"][cj["qc"]["% falla últimos 30 días"] >= 20]
        if len(malos):
            hallazgos.append("**Falla de comunicación** en los últimos 30 días: " +
                             ", ".join(f"{a} ({b:.0f} %)" for a, b in
                                       zip(malos["Nodo"], malos["% falla últimos 30 días"])) + ".")
            recom.append("Revisar en campo cable, conectores, humedad en la caja y alimentación del "
                         "DT2485; si un nodo deja de reportar se pierde el cálculo por encima de él.")
    if es_sonda:
        ia = int(np.argmin(np.abs(np.asarray((tiempos - t_fin) / pd.Timedelta(seconds=1)))))
        cs = cj["CA"][ia]
        v = cs[np.isfinite(cs)]
        if v.size:
            med = np.median(v)
            mad = 1.4826 * np.median(np.abs(v - med))
            frac = (np.abs(v - med) > max(4 * mad, 1e-9)).mean()
            if frac > 0.1:
                hallazgos.append(f"**Checksum irregular** en la última lectura ({frac * 100:.0f} % de "
                                 "puntos atípicos): revisar la lectura antes de interpretarla.")
                recom.append("Repetir la lectura de sonda si el checksum es irregular.")

    span = (tiempos[-1] - tiempos[0]) / pd.Timedelta(days=1)
    if span > 60 and (r["t_base"] - tiempos[0]) / pd.Timedelta(days=1) < 14:
        hallazgos.append("**La lectura base es de los primeros días del registro.** Si coincide con la "
                         "instalación, los sensores aún se estaban asentando y parte del desplazamiento "
                         "calculado puede no ser real.")
        recom.append("Elegir como base una lectura posterior al asentamiento (por ejemplo, 1 a 2 meses "
                     "después de instalar) y volver a revisar la interpretación.")
    if dias < 30:
        recom.append("El periodo entre base y lectura actual es corto (menos de 30 días); "
                     "las conclusiones de tendencia son preliminares.")

    # --- Nivel general ---
    ev_vel = any(ev["hasta"] >= t_fin - pd.Timedelta(days=2 * cfg["ventana"])
                 for ev in cj.get("eventos", []))
    alarma = nivel_vel == "rojo" or any("acelerando" in h for h in hallazgos)
    if alarma and not ev_vel:
        nivel, titular = "rojo", "Atención: movimiento activo"
    elif ev_medio or (alarma and ev_vel):
        nivel, titular = "amarillo", "Cambio brusco en los datos: verificar antes de interpretar"
    elif significativo and (nivel_vel == "amarillo" or patron == "concentrado"):
        nivel, titular = "amarillo", "Movimiento medible: requiere seguimiento"
    elif significativo:
        nivel, titular = "verde", "Movimiento pequeño y lento"
    else:
        nivel, titular = "verde", "Pozo estable: sin desplazamiento significativo"
    if not recom:
        recom.append("Continuar con la frecuencia de monitoreo actual.")
    return {"nivel": nivel, "titular": titular, "hallazgos": hallazgos, "recom": recom}


GUIA_DT2485 = """
| Columna del archivo | Qué significa |
|---|---|
| **TIMESTAMP** | Fecha y hora de la lectura. |
| **RECORD** | Número consecutivo del registro en el datalogger. |
| **BATTERY** | Voltaje de la batería del DT2485 (V). |
| **Axis A n** | Inclinación del tramo del nodo *n* en la dirección A, como **seno del ángulo** respecto a la vertical. 0.01 ≈ 0.57°. Multiplicado por la longitud del tramo da la desviación en mm. |
| **Axis B n** | Igual que A, en la dirección perpendicular (B). |
| **Temp n** | Temperatura interna del sensor *n* (°C). Sirve para identificar efecto térmico. |
| **0.999998** | Código de falla: el logger no recibió respuesta del sensor en esa lectura. La temperatura aparece como 0.00. |
| Filas del encabezado (Model, Serial Number, Current Time…) | Datos del datalogger: modelo, serie, intervalo de lectura y hora al descargar. |
| Filas Serial / MB Addr / TR / SR / Null / Retry… | Número de serie, dirección Modbus de cada sensor y estadísticas de comunicación del logger (ver manual de RST). |
| Columnas repetidas al final ("108256 (1)"…) | Copia de las lecturas identificada por número de serie del sensor; la app no las usa. |

**Importante:** el valor de *Axis A* por sí solo no indica movimiento; indica la inclinación del tubo.
El movimiento es el **cambio** de esa inclinación respecto a la lectura base, sumado desde el fondo.
"""

GUIA_GRAFICAS = """
- **Acumulado:** cuánto se ha movido el tubo en cada profundidad respecto a la lectura base. El fondo
  es fijo (0 mm). Si la curva se separa del cero a partir de cierta profundidad, ahí empieza el movimiento.
  Una curva recta y pegada al cero indica un pozo estable.
- **Incremental:** cuánto se movió cada tramo por separado. Un pico marca la profundidad donde se
  concentra el movimiento (posible zona de cortante).
- **Absoluto:** la forma física del tubo (su inclinación de instalación). No es movimiento.
- **Desplazamiento vs tiempo:** cómo ha evolucionado el movimiento en una profundidad. Una línea
  horizontal es estable; una que sube cada vez más rápido indica aceleración.
- **Velocidad:** el ritmo reciente del movimiento (mm/mes); es lo que define el semáforo.
- **Vista en planta:** hacia qué dirección geográfica se mueve el pozo.
"""

GUIA_SONDA = """
| Dato | Qué significa |
|---|---|
| **Depth / Profundidad** | Profundidad a la que se tomó la lectura (normalmente cada 0.5 m). |
| **A0 / A180** | Lecturas del eje A con la sonda orientada a la ranura A0 y luego girada 180°. |
| **B0 / B180** | Lo mismo para el eje B (perpendicular). |
| **(A0 − A180)/2** | Inclinación real del tramo; al combinar las dos pasadas se cancela el error propio de la sonda. |
| **Checksum (A0 + A180)** | Debe ser casi constante en todo el pozo. Si salta, esa lectura tiene un error. |
"""


# =========================================================
# GRÁFICAS
# =========================================================
def _rango_sim(*arrs):
    vals = []
    for a in arrs:
        a = np.abs(np.asarray(a, float)) if a is not None else np.array([])
        a = a[np.isfinite(a)]
        if a.size:
            vals.append(a.max())
    m = max(vals + [0.0])
    m = m * 1.15 if m > 0 else 1.0
    return [-m, m]


def _traza(x, y, nombre, color, ancho=2.0, texto=None, dash=None, modo="lines+markers"):
    return go.Scatter(
        x=x, y=y, name=nombre, mode=modo, text=texto,
        line=dict(color=color, width=ancho, dash=dash), marker=dict(size=6),
        hovertemplate="%{x:.3f}<br>%{y:.2f} m<extra>" + nombre + "</extra>",
    )


def fig_perfil(trazas, titulo, xlab, zmax, simetrico=True):
    fig = go.Figure(trazas)
    fig.update_yaxes(title="Profundidad (m)", range=[zmax * 1.03, -zmax * 0.02], autorange=False)
    xs = [np.asarray(tr.x, float) for tr in trazas]
    if simetrico:
        fig.update_xaxes(range=_rango_sim(*xs))
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.6)
    fig.update_layout(title=titulo, xaxis_title=xlab, template="plotly_white", height=620,
                      legend=dict(orientation="h", y=-0.12), margin=dict(t=60))
    return fig


def _fmt(t):
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")


# =========================================================
# INTERFAZ
# =========================================================
def _def(k, v):
    st.session_state.setdefault(k, v)


def barra_lateral():
    sb = st.sidebar
    cfg = {}

    # --- Ficha guardada ---
    with sb.expander("💾 Ficha del pozo (cargar / guardar)"):
        up = st.file_uploader("Cargar ficha (.json)", type=["json"], key="ficha_up")
        if up is not None and st.session_state.get("_ficha_id") != f"{up.name}{up.size}":
            datos = json.load(up)
            for k, v in datos.items():
                st.session_state["f_" + k] = float(v) if isinstance(v, (int, float)) \
                    and not isinstance(v, bool) and k not in ("nodo1",) else v
            st.session_state["_ficha_id"] = f"{up.name}{up.size}"

    cfg["modo"] = sb.radio(
        "Fuente de datos",
        ["Inclinómetro IPI (DT2485)", "Sonda manual RST", "Comparación IPI vs sonda",
         "Diagnóstico de sensores (DT2485)"],
    )
    usa_ipi = cfg["modo"] != "Sonda manual RST"
    usa_sonda = cfg["modo"] in ("Sonda manual RST", "Comparación IPI vs sonda")

    sb.header("📍 Ficha técnica")
    _def("f_pozo", "PROYECTO")
    _def("f_este", 500000.0)
    _def("f_norte", 2800000.0)
    _def("f_cota", 150.0)
    cfg["pozo"] = sb.text_input("Identificador del pozo", key="f_pozo")
    cfg["este"] = sb.number_input("Coordenada Este (X / UTM)", format="%.2f", key="f_este")
    cfg["norte"] = sb.number_input("Coordenada Norte (Y / UTM)", format="%.2f", key="f_norte")
    cfg["cota"] = sb.number_input(
        "Cota del nivel de referencia de las profundidades (msnm)", format="%.3f", key="f_cota",
        help="Cota desde la que se miden las profundidades (p. ej. el nivel de terreno N.P. de la "
             "ficha de instalación). La cota de cada punto = esta cota − profundidad.")

    cfg["dayfirst"] = sb.checkbox("Fechas en formato día/mes/año", value=False)

    if usa_ipi:
        sb.header("📡 Cadena IPI (DT2485)")
        cfg["archivo_ipi"] = sb.file_uploader("CSV del DT2485", type=["csv", "txt", "dat"], key="up_ipi")
        _def("f_az_ipi", 0.0)
        _def("f_prof_ipi", 23.77)
        _def("f_offset_ipi", 0.0)
        _def("f_nodo1", "Superficie (arriba)")
        cfg["az_ipi"] = sb.number_input("Azimut del eje A+ (°)", key="f_az_ipi")
        cfg["prof_ipi"] = sb.number_input("Longitud total de la cadena (m)", format="%.2f",
                                          min_value=0.1, key="f_prof_ipi")
        cfg["offset_ipi"] = sb.number_input(
            "Prof. del tope del nodo superior (m)", format="%.2f", min_value=-5.0, key="f_offset_ipi",
            help="Negativo si el tope de la cadena queda por encima del nivel de referencia "
                 "(dentro del brocal).")
        cfg["nodo1"] = sb.radio("El nodo 1 está en:", ["Superficie (arriba)", "Fondo (abajo)"],
                                key="f_nodo1")
        cfg["umbral"] = sb.number_input("Rango válido |sin θ| ≤", value=0.3, min_value=0.01,
                                        max_value=1.0, step=0.05,
                                        help="Lecturas fuera de este rango se descartan.")
        cfg["agrupar"] = sb.selectbox(
            "Agrupar lecturas", ["Promedio diario", "Promedio horario", "Original (sin agrupar)"],
            help="El promedio diario reduce el ruido y el efecto térmico del día/noche. "
                 "Se calcula después de la limpieza.")
        cfg["picos"] = sb.checkbox(
            "Filtrar picos aislados", value=True,
            help="Mediana móvil en el tiempo por sensor. Revisa la pestaña de calidad: "
                 "un filtro agresivo podría ocultar un movimiento real.")
    else:
        cfg["archivo_ipi"] = None

    if usa_sonda:
        sb.header("🔦 Sonda manual RST")
        cfg["archivos_sonda"] = sb.file_uploader(
            "CSV de la app del celular (uno por lectura)", type=["csv", "txt"],
            accept_multiple_files=True, key="up_sonda")
        _def("f_az_sonda", 0.0)
        cfg["az_sonda"] = sb.number_input("Azimut de la ranura A0 (°)", key="f_az_sonda")
        cfg["unidad"] = sb.selectbox("Unidades de las lecturas", list(UNIDADES_SONDA),
                                     help="Confirmar con el archivo exportado por la app.")
        cfg["L_sonda"] = sb.number_input("Intervalo de lectura / base de la sonda (m)",
                                         value=0.5, min_value=0.1, format="%.3f")
        cfg["usar_bias"] = sb.checkbox("Corrección de bias shift", value=False,
                                       help="Supone que el tramo inferior (zona estable) no se mueve.")
        cfg["z_bias"] = sb.number_input("Zona estable desde (m)", value=0.0, min_value=0.0,
                                        format="%.2f", disabled=not cfg["usar_bias"])
    else:
        cfg["archivos_sonda"] = []

    sb.header("🎯 Análisis")
    cfg["zmax"] = sb.number_input("Evaluar hasta profundidad (m) — 0 = todo", value=0.0,
                                  min_value=0.0, format="%.2f",
                                  help="El fondo del último tramo incluido se toma como base fija.")
    cfg["usar_mean"] = sb.checkbox("Promediar varias lecturas (Mean)", value=False)
    cfg["componentes"] = sb.radio("Componentes a graficar", ["Ejes A / B", "Norte / Este"])
    cfg["ventana"] = sb.number_input("Ventana para velocidad (días)", value=30, min_value=1)
    c1, c2 = sb.columns(2)
    cfg["u_verde"] = c1.number_input("Verde < (mm/mes)", value=0.5, min_value=0.0)
    cfg["u_rojo"] = c2.number_input("Rojo > (mm/mes)", value=2.0, min_value=0.0)
    sb.caption("Ajusta los umbrales a los del plan de auscultación de la presa.")
    cfg["min_sig"] = sb.number_input(
        "Movimiento mínimo significativo (mm)", value=2.0, min_value=0.1, step=0.5,
        help="Por debajo de este valor se considera dentro de la precisión del sistema. "
             "La app usa este valor o 3 veces el ruido observado, el que sea mayor.")
    _def("f_usar_abajo", False)
    usar_abajo = sb.checkbox("Indicar dirección del movimiento esperado / aguas abajo",
                             key="f_usar_abajo")
    _def("f_az_abajo", 0.0)
    az_abajo = sb.number_input("Azimut del movimiento esperado (°)", key="f_az_abajo",
                               disabled=not usar_abajo)
    cfg["az_abajo"] = az_abajo if usar_abajo else None

    ficha = {k[2:]: v for k, v in st.session_state.items() if k.startswith("f_")}
    if "L_actual" in st.session_state:
        ficha["L"] = st.session_state["L_actual"]
    sb.download_button("💾 Guardar ficha (.json)", json.dumps(ficha, indent=2, ensure_ascii=False),
                       file_name=f"ficha_{cfg['pozo']}.json", mime="application/json")
    return cfg


@st.cache_data(show_spinner=False)
def _leer_dt2485_cache(raw, dayfirst, version):
    return leer_dt2485(raw, dayfirst)


@st.cache_data(show_spinner=False)
def _leer_sonda_cache(raw, nombre, dayfirst, mapeo_json, version):
    return leer_sonda(raw, nombre, dayfirst, mapeo_json)


def cargar_ipi(cfg):
    try:
        d = _leer_dt2485_cache(cfg["archivo_ipi"].getvalue(), cfg["dayfirst"], VERSION_LECTORES)
    except Exception as e:  # noqa: BLE001
        st.error(f"No se pudo leer el archivo del DT2485: {e}")
        return None
    if len(d["tiempos"]) == 0:
        st.error("El archivo no tiene lecturas con fecha válida. Revisa el formato de fecha.")
        return None

    A, malasA, picosA = limpiar(d["A"], cfg["umbral"], cfg["picos"])
    if d["uniaxial"]:
        B, malasB, picosB = d["B"], np.zeros(len(d["nodos"]), int), np.zeros(len(d["nodos"]), int)
    else:
        B, malasB, picosB = limpiar(d["B"], cfg["umbral"], cfg["picos"])

    N = len(d["nodos"])
    tiempos, temp = d["tiempos"], d["temp"]
    st.info(
        f"**DT2485:** {N} nodos {'(uniaxial, solo eje A)' if d['uniaxial'] else '(biaxial)'} · "
        f"{len(tiempos)} lecturas del {_fmt(tiempos[0])} al {_fmt(tiempos[-1])}"
    )
    if d.get("filas_reloj_malo", 0):
        st.warning(f"🕒 Se descartaron **{d['filas_reloj_malo']} lecturas con fecha posterior a la "
                   "descarga** (salto del reloj del datalogger). Conviene revisar la hora del DT2485.")
    total = int(malasA.sum() + malasB.sum() + picosA.sum() + picosB.sum())
    if total:
        st.warning(f"🧹 Se descartaron **{total} lecturas** (rango, código de falla o picos). "
                   "Detalle por nodo en la pestaña *Calidad de datos*.")

    # Porcentaje de falla en los últimos 30 días (detecta sensores que se están perdiendo)
    falla = np.zeros_like(d["A"], dtype=bool)
    for cod in CODIGOS_FALLA:
        falla |= np.isclose(np.abs(d["A"]), cod, atol=5e-7)
    recientes = tiempos >= tiempos[-1] - pd.Timedelta(days=30)
    pct30 = falla[recientes].mean(axis=0) * 100
    malos = [f"Nodo {d['nodos'][i]} ({pct30[i]:.0f}%)" for i in range(N) if pct30[i] >= 20]
    if malos:
        st.error("📡 Nodos con muchas lecturas fallidas en los últimos 30 días: " + ", ".join(malos)
                 + ". Revisar cable, conexiones y alimentación de la cadena.")

    # Agrupación en el tiempo (después de limpiar)
    if cfg["agrupar"] != "Original (sin agrupar)":
        regla = "D" if cfg["agrupar"] == "Promedio diario" else "h"
        total = pd.Series(1, index=tiempos).resample(regla).sum()

        def agr(m):
            # Un periodo con menos del 50 % de lecturas válidas queda sin valor: con pocas lecturas
            # el promedio queda sesgado por la hora del día (efecto térmico)
            df_m = pd.DataFrame(m, index=tiempos)
            prom = df_m.resample(regla).mean()
            frac = df_m.notna().resample(regla).sum().div(total.replace(0, np.nan), axis=0)
            return prom.where(frac >= 0.5)
        dfA = agr(A)
        filas = dfA.notna().any(axis=1).to_numpy()
        A = dfA.to_numpy()[filas]
        B = agr(B).to_numpy()[filas]
        if temp is not None:
            temp = agr(temp).to_numpy()[filas]
        tiempos = pd.DatetimeIndex(dfA.index[filas])

    # --- Geometría ---
    orden = list(range(N)) if cfg["nodo1"].startswith("Superficie") else list(range(N))[::-1]
    L_guardada = st.session_state.get("f_L")
    L0 = [cfg["prof_ipi"] / N] * N
    L_ini = L_guardada if isinstance(L_guardada, list) and len(L_guardada) == N else L0
    geo = pd.DataFrame({"Nodo": [f"Nodo {d['nodos'][i]}" for i in orden],
                        "Longitud del tramo (m)": L_ini})
    with st.expander("⚙️ Geometría de la cadena IPI (de arriba hacia abajo)"):
        st.caption("Por defecto todos los tramos miden lo mismo (longitud total / nodos). "
                   "Edita la longitud si la cadena tiene tramos distintos.")
        geo = st.data_editor(geo, disabled=["Nodo"], hide_index=True,
                             key=f"geo_{N}_{cfg['nodo1']}_{cfg['prof_ipi']}")
    L = pd.to_numeric(geo["Longitud del tramo (m)"], errors="coerce").fillna(L0[0]).to_numpy(float)
    L = np.where(L > 0, L, L0[0])
    st.session_state["L_actual"] = L.tolist()
    tops = cfg["offset_ipi"] + np.cumsum(L) - L

    qc = pd.DataFrame({
        "Nodo": geo["Nodo"],
        "Descartadas A (rango/código)": malasA[orden],
        "Picos A": picosA[orden],
        "Descartadas B (rango/código)": malasB[orden],
        "Picos B": picosB[orden],
        "% falla últimos 30 días": np.round(pct30[orden], 1),
    })
    return {
        "fuente": "IPI DT2485",
        "tiempos": tiempos,
        "A": A[:, orden], "B": B[:, orden],
        "temp": temp[:, orden] if temp is not None else None,
        "tops": tops, "L": L, "bottoms": tops + L,
        "etiquetas": list(geo["Nodo"]),
        "uniaxial": d["uniaxial"], "qc": qc,
        "eventos": [dict(ev, nodos=[orden.index(i) for i in ev["nodos"]])
                    for ev in detectar_saltos(d["tiempos"], d["A"], d["B"])[0]],
    }


def cargar_sonda(cfg):
    archivos = cfg["archivos_sonda"]
    mapeo = st.session_state.get("mapeo_sonda", "")
    lecturas, pendientes = [], []
    for f in archivos:
        try:
            lecturas.append(_leer_sonda_cache(f.getvalue(), f.name, cfg["dayfirst"], mapeo, VERSION_LECTORES))
        except FaltaMapeo as e:
            pendientes.append((f.name, e.columnas))
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo leer {f.name}: {e}")

    if pendientes:
        nombre, columnas = pendientes[0]
        st.warning(f"No se reconocieron automáticamente las columnas de **{nombre}** "
                   f"({len(pendientes)} archivo(s)). Indica qué columna es cada una:")
        opc = ["—"] + columnas
        cols = st.columns(5)
        sel = {k: cols[i].selectbox(k, opc, key=f"map_{k}")
               for i, k in enumerate(["prof", "A0", "A180", "B0", "B180"])}
        if st.button("Aplicar mapeo de columnas"):
            st.session_state["mapeo_sonda"] = json.dumps(
                {k: (v if v != "—" else None) for k, v in sel.items()})
            st.rerun()
    if not lecturas:
        return None

    meta = pd.DataFrame({
        "Archivo": [l["archivo"] for l in lecturas],
        "Pozo": [l["pozo"] for l in lecturas],
        "Fecha": [l["fecha"] for l in lecturas],
        "Puntos": [len(l["tabla"]) for l in lecturas],
        "Eje B": ["Sí" if l["tiene_b"] else "No" for l in lecturas],
    })
    with st.expander("🗂️ Lecturas de sonda cargadas (corrige pozo o fecha si hace falta)",
                     expanded=meta["Fecha"].isna().any()):
        meta = st.data_editor(
            meta, hide_index=True, disabled=["Archivo", "Puntos", "Eje B"],
            column_config={"Fecha": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")},
            key="meta_sonda_" + "|".join(meta["Archivo"]),
        )
    for l, (_, fila) in zip(lecturas, meta.iterrows()):
        l["pozo"], l["fecha"] = fila["Pozo"], pd.to_datetime(fila["Fecha"])

    sin_fecha = [l["archivo"] for l in lecturas if pd.isna(l["fecha"])]
    if sin_fecha:
        st.warning("Sin fecha (no se usan hasta que la captures arriba): " + ", ".join(sin_fecha))
    lecturas = [l for l in lecturas if pd.notna(l["fecha"])]
    if not lecturas:
        return None

    pozos = sorted({str(l["pozo"]) for l in lecturas})
    pozo = st.selectbox("Pozo de la sonda a analizar", pozos) if len(pozos) > 1 else pozos[0]
    lecturas = sorted([l for l in lecturas if str(l["pozo"]) == pozo], key=lambda l: l["fecha"])

    cj = armar_sonda(lecturas, cfg["unidad"], cfg["L_sonda"])
    paso = np.diff(cj["tops"])
    if paso.size and not np.allclose(paso, cfg["L_sonda"], atol=0.01):
        st.warning(f"El espaciamiento de las lecturas (mediana {np.median(paso):.3f} m) no coincide "
                   f"con el intervalo configurado ({cfg['L_sonda']:.3f} m). Revisa el intervalo.")
    st.info(f"**Sonda RST — pozo {pozo}:** {len(lecturas)} lecturas, "
            f"{len(cj['tops'])} profundidades ({cj['tops'][0]:.2f} a {cj['tops'][-1]:.2f} m)"
            + (" · solo eje A" if cj["uniaxial"] else ""))
    return cj


def selector_lecturas(tiempos, usar_mean, key, titulo=""):
    etq = [_fmt(t) for t in tiempos]
    n = len(etq)
    opciones = list(range(n))
    if titulo:
        st.markdown(f"**{titulo}**")
    st.caption("Usa como BASE una lectura estable, tomada cuando ya terminó el asentamiento "
               "de la instalación (no la primera lectura del día de instalación).")
    c1, c2 = st.columns(2)
    if not usar_mean:
        b = c1.selectbox("🟢 Lectura BASE (cero)", opciones, index=0,
                         format_func=lambda i: etq[i], key=key + "_b")
        a = c2.selectbox("🔴 Lectura ACTUAL", opciones, index=n - 1,
                         format_func=lambda i: etq[i], key=key + "_a")
        return [b], [a]
    b = c1.multiselect("🟢 Lecturas BASE (promedio)", opciones, default=[0],
                       format_func=lambda i: etq[i], key=key + "_mb")
    a = c2.multiselect("🔴 Lecturas ACTUAL (promedio)", opciones, default=[n - 1],
                       format_func=lambda i: etq[i], key=key + "_ma")
    return (b or [0]), (a or [n - 1])


def vista_individual(cj, az, cfg, key, es_sonda):
    cj = recortar(cj, cfg["zmax"])
    if cj is None:
        st.warning("La profundidad a evaluar es menor que el primer tramo.")
        return
    tiempos = cj["tiempos"]
    idx_b, idx_a = selector_lecturas(tiempos, cfg["usar_mean"], key)
    z_bias = cfg["z_bias"] if es_sonda and cfg["usar_bias"] else None
    r = procesar(cj, idx_b, idx_a, z_bias)
    prof, zmax = r["prof"], r["prof"][-1]
    etq_perfil = cj["etiquetas"] + ["Base fija"]
    rotado = cfg["componentes"].startswith("Norte")

    def comps(a, b):
        if rotado:
            return rotar(a, b, az), ("Norte", "Este")
        return (a, b), ("Eje A", "Eje B")

    txt_b = _fmt(r["t_base"]) + (f" (prom. {len(idx_b)})" if len(idx_b) > 1 else "")
    txt_a = _fmt(r["t_act"]) + (f" (prom. {len(idx_a)})" if len(idx_a) > 1 else "")
    dias = (r["t_act"] - r["t_base"]) / pd.Timedelta(days=1)
    resul = np.hypot(r["cumA"], r["cumB"])
    k_max = int(np.argmax(resul))
    n_cur, e_cur = rotar(r["cumA"], r["cumB"], az)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Base", txt_b)
    m2.metric("Actual", txt_a)
    m3.metric("Tiempo transcurrido", f"{dias:.1f} días", f"{dias / DIAS_POR_MES:.1f} meses",
              delta_color="off")
    m4.metric("Desplazamiento resultante máx.", f"{resul[k_max]:.2f} mm",
              f"a {prof[k_max]:.2f} m · dir. {direccion(n_cur[k_max], e_cur[k_max]):.0f}°",
              delta_color="off")
    if dias <= 0:
        st.warning("⚠️ La lectura ACTUAL debe ser posterior a la BASE.")
    for ev in cj.get("eventos", []):
        if ev["hasta"] > r["t_base"] and ev["desde"] < r["t_act"]:
            st.error("⚡ Entre la base y la lectura actual hay un **cambio brusco simultáneo** "
                     + _texto_evento(ev, cj["etiquetas"], float(np.median(cj["L"])))
                     + ". Probablemente una intervención en el equipo: elige una base posterior "
                       "o confírmalo en campo antes de interpretar el desplazamiento.")
    if r["faltantes"].any():
        falt = [cj["etiquetas"][i] for i in np.where(r["faltantes"])[0]]
        st.warning("⚠️ Tramos sin dato en la base o en la actual (se tomaron como 0 mm en el "
                   "acumulado, lo que puede subestimar el movimiento): " + ", ".join(falt))

    vA, nv = velocidad(tiempos, r["cumA_all"], r["t_fin"], cfg["ventana"])
    vB, _ = velocidad(tiempos, r["cumB_all"], r["t_fin"], cfg["ventana"])

    tabs_todas = st.tabs(["🧠 Interpretación", "📊 Acumulado", "📉 Incremental", "📐 Absoluto",
                          "⏱️ Desplazamiento vs tiempo", "🚀 Velocidad", "🧭 Vista en planta",
                          "🔎 Calidad de datos", "📋 Tabla y exportación", "📖 Metodología"])
    tab_interp, tabs = tabs_todas[0], tabs_todas[1:]

    # ---------- 0. Interpretación ----------
    interp = interpretar(cj, r, vA, vB, cfg, az, es_sonda)
    with tab_interp:
        caja = {"verde": st.success, "amarillo": st.warning, "rojo": st.error}[interp["nivel"]]
        icono = {"verde": "🟢", "amarillo": "🟡", "rojo": "🔴"}[interp["nivel"]]
        caja(f"### {icono} {interp['titular']}")
        st.markdown("#### ¿Qué nos dicen los datos?")
        for h in interp["hallazgos"]:
            st.markdown(f"- {h}")
        st.markdown("#### ¿Qué hacer?")
        for rc in interp["recom"]:
            st.markdown(f"- {rc}")
        st.caption("Interpretación automática basada en reglas y en los parámetros de la barra lateral. "
                   "Es un apoyo para revisar los datos; la decisión final corresponde al especialista "
                   "geotécnico, considerando la geología, el nivel del embalse y los demás instrumentos.")
        with st.expander("📘 ¿Qué significa cada dato del archivo?"):
            st.markdown(GUIA_SONDA if es_sonda else GUIA_DT2485)
        with st.expander("📘 ¿Cómo se leen las gráficas?"):
            st.markdown(GUIA_GRAFICAS)

    # ---------- 1. Acumulado ----------
    with tabs[0]:
        extras = st.multiselect("Superponer otras lecturas (contra la misma base)",
                                list(range(len(tiempos))), format_func=lambda i: _fmt(tiempos[i]),
                                key=key + "_sup")
        (c1, c2), (n1, n2) = comps(r["cumA"], r["cumB"])
        cols = st.columns(3)
        for j, (serie, nombre) in enumerate([(c1, n1), (c2, n2), (resul, "Resultante")]):
            trazas = []
            for i, k in enumerate(extras):
                (e1, e2), _ = comps(r["cumA_all"][k], r["cumB_all"][k])
                ex = [e1, e2, np.hypot(e1, e2)][j]
                trazas.append(_traza(ex, prof, _fmt(tiempos[k]), PALETA[i % len(PALETA)], 1.3))
            trazas.append(_traza(serie, prof, txt_a, COLOR_ACTUAL, 2.5, texto=etq_perfil))
            cols[j].plotly_chart(fig_perfil(trazas, f"Acumulado — {nombre}", "mm", zmax,
                                            simetrico=j < 2), key=f"{key}_cum{j}")

    # ---------- 2. Incremental ----------
    with tabs[1]:
        (c1, c2), (n1, n2) = comps(r["incA"], r["incB"])
        cols = st.columns(2)
        for j, (serie, nombre) in enumerate([(c1, n1), (c2, n2)]):
            trazas = []
            for i, k in enumerate(extras):
                incs = [r["cumA_all"][k][:-1] - r["cumA_all"][k][1:],
                        r["cumB_all"][k][:-1] - r["cumB_all"][k][1:]]
                (e1, e2), _ = comps(*incs)
                trazas.append(_traza([e1, e2][j], cj["tops"], _fmt(tiempos[k]),
                                     PALETA[i % len(PALETA)], 1.3))
            trazas.append(_traza(serie, cj["tops"], txt_a, COLOR_ACTUAL, 2.5, texto=cj["etiquetas"]))
            cols[j].plotly_chart(fig_perfil(trazas, f"Incremental por tramo — {nombre}", "mm", zmax),
                                 key=f"{key}_inc{j}")
        st.caption("Cada punto es el desplazamiento del tramo que inicia en esa profundidad. "
                   "Un pico marca la profundidad donde se concentra el movimiento.")

    # ---------- 3. Absoluto ----------
    with tabs[2]:
        (c1, c2), (n1, n2) = comps(r["absA"], r["absB"])
        cols = st.columns(2)
        for j, (serie, nombre) in enumerate([(c1, n1), (c2, n2)]):
            cols[j].plotly_chart(
                fig_perfil([_traza(serie, prof, txt_a, "#1f77b4", texto=etq_perfil)],
                           f"Posición absoluta del ademe — {nombre}",
                           "Desviación respecto a la vertical (mm)", zmax, simetrico=False),
                key=f"{key}_abs{j}")
        st.caption("Forma física de la tubería en la lectura actual (suma de L·sin θ desde el fondo). "
                   "No es un desplazamiento: incluye la inclinación de instalación.")

    # ---------- 4. Desplazamiento vs tiempo ----------
    with tabs[3]:
        jz = st.selectbox("Profundidad", list(range(len(prof))),
                          format_func=lambda i: f"{prof[i]:.2f} m — {etq_perfil[i]}", key=key + "_tz")
        (s1, s2), (n1, n2) = comps(r["cumA_all"][:, jz], r["cumB_all"][:, jz])
        fig = go.Figure([
            _traza(tiempos, s1, n1, "#1f77b4"),
            _traza(tiempos, s2, n2, "#2ca02c"),
            _traza(tiempos, np.hypot(s1, s2), "Resultante", COLOR_ACTUAL, 2.5),
        ])
        for t, color in ((r["t_base"], "green"), (r["t_act"], "red")):
            fig.add_vline(x=pd.Timestamp(t).to_pydatetime(), line_dash="dot", line_color=color)
        fig.update_traces(hovertemplate="%{x}<br>%{y:.2f} mm")
        fig.update_layout(title=f"Desplazamiento acumulado a {prof[jz]:.2f} m",
                          yaxis_title="mm", template="plotly_white", height=450)
        st.plotly_chart(fig, key=f"{key}_time")
        if cj.get("temp") is not None:
            jt = min(jz, cj["temp"].shape[1] - 1)
            figt = go.Figure([_traza(tiempos, cj["temp"][:, jt], f"Temp. {cj['etiquetas'][jt]}",
                                     "#ff7f0e")])
            figt.update_layout(title=f"Temperatura — {cj['etiquetas'][jt]}", yaxis_title="°C",
                               template="plotly_white", height=300)
            st.plotly_chart(figt, key=f"{key}_temp")
            st.caption("Si el desplazamiento sube y baja junto con la temperatura, "
                       "probablemente es deriva térmica del sensor y no movimiento real.")

    # ---------- 5. Velocidad ----------
    with tabs[4]:
        vR = np.hypot(vA, vB) if vA is not None else None
        vR_sel = vR.copy() if vR is not None else None
        if vR_sel is not None:
            vR_sel[-1] = np.nan
        if vR_sel is None or not np.isfinite(vR_sel).any():
            st.info(f"Se necesitan al menos 2 lecturas válidas en los {cfg['ventana']} días previos "
                    "a la lectura actual. Amplía la ventana de velocidad en la barra lateral.")
        else:
            kv = int(np.nanargmax(vR_sel))
            k1, k2, k3 = st.columns(3)
            k1.metric("Lecturas en la ventana", f"{nv}", f"{cfg['ventana']} días", delta_color="off")
            k2.metric("Velocidad resultante máx.", f"{vR[kv]:.3f} mm/mes",
                      f"a {prof[kv]:.2f} m", delta_color="off")
            k3.metric("Velocidad media desde la base",
                      f"{resul[k_max] / (dias / DIAS_POR_MES):.3f} mm/mes" if dias > 0 else "—",
                      "en el punto de máx. desplazamiento", delta_color="off")
            if vR[kv] < cfg["u_verde"]:
                st.success(f"🟢 **VERDE** — velocidad < {cfg['u_verde']} mm/mes.")
            elif vR[kv] <= cfg["u_rojo"]:
                st.warning(f"🟡 **AMARILLO** — velocidad entre {cfg['u_verde']} y {cfg['u_rojo']} "
                           "mm/mes. Aumentar la frecuencia de lectura y revisar condiciones.")
            else:
                st.error(f"🔴 **ROJO** — velocidad > {cfg['u_rojo']} mm/mes. "
                         "Notificar al especialista geotécnico.")
            (c1, c2), (n1, n2) = comps(vA, vB)
            trazas = [_traza(c1, prof, n1, "#1f77b4"), _traza(c2, prof, n2, "#2ca02c"),
                      _traza(vR, prof, "Resultante", COLOR_ACTUAL, 2.5, texto=etq_perfil)]
            st.plotly_chart(fig_perfil(trazas, "Perfil de velocidad (pendiente en la ventana)",
                                       "mm/mes", zmax), key=f"{key}_vel")
            st.caption("La velocidad es la pendiente (mínimos cuadrados) del desplazamiento "
                       "acumulado de las lecturas dentro de la ventana; refleja la tendencia reciente.")

    # ---------- 6. Vista en planta ----------
    with tabs[5]:
        cols = st.columns(2)
        fig = go.Figure(go.Scatter(
            x=e_cur, y=n_cur, mode="lines+markers+text", text=[f"{p:.1f}" for p in prof],
            textposition="top right",
            marker=dict(size=8, color=prof, colorscale="Viridis", reversescale=True,
                        colorbar=dict(title="Prof. (m)")),
            hovertemplate="E %{x:.2f} mm<br>N %{y:.2f} mm<extra></extra>"))
        rg = _rango_sim(e_cur, n_cur)
        fig.update_layout(title=f"Planta del perfil acumulado — {txt_a}", template="plotly_white",
                          xaxis=dict(title="Este (mm)", range=rg),
                          yaxis=dict(title="Norte (mm)", range=rg, scaleanchor="x", scaleratio=1),
                          height=520)
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        cols[0].plotly_chart(fig, key=f"{key}_planta")

        jp = cols[1].selectbox("Trayectoria en el tiempo de la profundidad",
                               list(range(len(prof))), format_func=lambda i: f"{prof[i]:.2f} m",
                               key=key + "_tray")
        n_all, e_all = rotar(r["cumA_all"][:, jp], r["cumB_all"][:, jp], az)
        figt = go.Figure(go.Scatter(
            x=e_all, y=n_all, mode="lines+markers", text=[_fmt(t) for t in tiempos],
            marker=dict(size=6, color=np.arange(len(tiempos)), colorscale="Blues"),
            hovertemplate="%{text}<br>E %{x:.2f} mm · N %{y:.2f} mm<extra></extra>"))
        rg2 = _rango_sim(e_all, n_all)
        figt.update_layout(title=f"Trayectoria a {prof[jp]:.2f} m", template="plotly_white",
                           xaxis=dict(title="Este (mm)", range=rg2),
                           yaxis=dict(title="Norte (mm)", range=rg2, scaleanchor="x", scaleratio=1),
                           height=520)
        figt.add_hline(y=0, line_dash="dash", line_color="gray")
        figt.add_vline(x=0, line_dash="dash", line_color="gray")
        cols[1].plotly_chart(figt, key=f"{key}_trayfig")
        st.caption(f"Rotación con azimut A+ = {az:.2f}°, suponiendo B+ a 90° en sentido horario de A+. "
                   "Verifica la convención de tu equipo; si el eje B sale invertido, la dirección "
                   "en planta saldrá reflejada.")

    # ---------- 7. Calidad de datos ----------
    with tabs[6]:
        if es_sonda:
            kq = st.selectbox("Lectura", list(range(len(tiempos))), index=idx_a[-1],
                              format_func=lambda i: f"{_fmt(tiempos[i])} — {cj['archivos'][i]}",
                              key=key + "_qc")
            cols = st.columns(2)
            for j, (cs, nom) in enumerate([(cj["CA"], "A0 + A180"), (cj["CB"], "B0 + B180")]):
                if np.all(np.isnan(cs[kq])):
                    cols[j].info(f"Sin datos para {nom}.")
                    continue
                cols[j].plotly_chart(
                    fig_perfil([_traza(cs[kq], cj["tops"], nom, "#9467bd")],
                               f"Checksum {nom}", "unidades del instrumento", zmax, simetrico=False),
                    key=f"{key}_cs{j}")
            filas = []
            for t in range(len(tiempos)):
                fila = {"Fecha": _fmt(tiempos[t]), "Archivo": cj["archivos"][t]}
                for cs, eje in ((cj["CA"], "A"), (cj["CB"], "B")):
                    v = cs[t][np.isfinite(cs[t])]
                    if v.size:
                        med = np.median(v)
                        mad = 1.4826 * np.median(np.abs(v - med))
                        fila[f"Checksum {eje} medio"] = round(float(v.mean()), 5)
                        fila[f"Checksum {eje} desv."] = round(float(v.std()), 5)
                        fila[f"Puntos atípicos {eje}"] = int((np.abs(v - med) > max(4 * mad, 1e-9)).sum())
                if r["biasA_all"] is not None:
                    fila["Bias A aplicado (sin θ)"] = float(r["biasA_all"][t])
                    fila["Bias B aplicado (sin θ)"] = float(r["biasB_all"][t])
                filas.append(fila)
            st.dataframe(pd.DataFrame(filas), hide_index=True)
            st.caption("El checksum (A0 + A180) debe mantenerse casi constante con la profundidad. "
                       "Saltos o mucha dispersión indican errores de lectura, sonda mal asentada "
                       "o cambio de sonda; esa lectura debe revisarse antes de interpretarla.")
        else:
            st.dataframe(cj["qc"], hide_index=True)
            jn = st.selectbox("Lectura cruda (sin θ) del nodo", list(range(len(cj["etiquetas"]))),
                              format_func=lambda i: cj["etiquetas"][i], key=key + "_raw")
            fig = go.Figure([_traza(tiempos, cj["A"][:, jn], "sin θ A", "#1f77b4")])
            if not cj["uniaxial"]:
                fig.add_trace(_traza(tiempos, cj["B"][:, jn], "sin θ B", "#2ca02c"))
            fig.update_layout(title=f"Serie limpia — {cj['etiquetas'][jn]}", yaxis_title="sin θ",
                              template="plotly_white", height=380)
            st.plotly_chart(fig, key=f"{key}_rawfig")

    # ---------- 8. Tabla y exportación ----------
    with tabs[7]:
        perfil = pd.DataFrame({
            "Pozo": cfg["pozo"], "Fuente": cj["fuente"],
            "Este_X": cfg["este"], "Norte_Y": cfg["norte"],
            "Punto": etq_perfil,
            "Profundidad (m)": prof,
            "Cota (msnm)": cfg["cota"] - prof,
            "Acum A (mm)": r["cumA"], "Acum B (mm)": r["cumB"],
            "Acum Norte (mm)": n_cur, "Acum Este (mm)": e_cur,
            "Resultante (mm)": resul,
            "Dirección (°)": direccion(n_cur, e_cur),
        })
        if vA is not None:
            perfil["Vel A (mm/mes)"] = vA
            perfil["Vel B (mm/mes)"] = vB
            perfil["Vel resultante (mm/mes)"] = np.hypot(vA, vB)
        tramos = pd.DataFrame({
            "Tramo": cj["etiquetas"],
            "Prof. superior (m)": cj["tops"], "Prof. inferior (m)": cj["bottoms"],
            "L (m)": cj["L"],
            "sin θ A actual": r["actA"], "sin θ B actual": r["actB"],
            "Δ sin θ A": r["dA"], "Δ sin θ B": r["dB"],
            "Incremental A (mm)": r["incA"], "Incremental B (mm)": r["incB"],
            "Sin dato": r["faltantes"],
        })
        st.subheader(f"Perfil — {txt_a} vs base {txt_b}")
        st.dataframe(perfil.round(4), hide_index=True)
        st.subheader("Tramos")
        st.dataframe(tramos.round(6), hide_index=True)

        nombre = f"{cfg['pozo']}_{pd.Timestamp(r['t_act']).strftime('%Y%m%d')}"
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Perfil (CSV)", perfil.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"perfil_{nombre}.csv", mime="text/csv")
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as xw:
                pd.DataFrame({
                    "Campo": ["Pozo", "Fuente", "Este X", "Norte Y", "Cota brocal", "Azimut A+",
                              "Lectura base", "Lectura actual"],
                    "Valor": [cfg["pozo"], cj["fuente"], cfg["este"], cfg["norte"], cfg["cota"],
                              az, txt_b, txt_a],
                }).to_excel(xw, sheet_name="Ficha", index=False)
                limpio = lambda s: s.replace("**", "")
                pd.DataFrame({
                    "Interpretación": [interp["titular"]] + [limpio(h) for h in interp["hallazgos"]]
                    + ["Recomendaciones:"] + [limpio(x) for x in interp["recom"]],
                }).to_excel(xw, sheet_name="Interpretación", index=False)
                perfil.to_excel(xw, sheet_name="Perfil", index=False)
                tramos.to_excel(xw, sheet_name="Tramos", index=False)
            c2.download_button("⬇️ Reporte (Excel)", buf.getvalue(), file_name=f"reporte_{nombre}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except ImportError:
            c2.caption("Instala `openpyxl` para exportar a Excel.")

    # ---------- 9. Metodología ----------
    with tabs[8]:
        st.markdown(METODOLOGIA)


def vista_comparacion(cj_ipi, cj_son, cfg):
    st.markdown("Compara el mismo pozo medido con la cadena IPI y con la sonda manual. "
                "Ambos se rotan a **Norte / Este** con su propio azimut para poder superponerlos.")
    cj_ipi, cj_son = recortar(cj_ipi, cfg["zmax"]), recortar(cj_son, cfg["zmax"])
    if cj_ipi is None or cj_son is None:
        st.warning("La profundidad a evaluar es menor que el primer tramo.")
        return
    bi, ai = selector_lecturas(cj_ipi["tiempos"], cfg["usar_mean"], "cmp_ipi", "Cadena IPI")
    bs, as_ = selector_lecturas(cj_son["tiempos"], cfg["usar_mean"], "cmp_son", "Sonda manual")
    ri = procesar(cj_ipi, bi, ai)
    rs = procesar(cj_son, bs, as_, cfg["z_bias"] if cfg["usar_bias"] else None)
    ni, ei = rotar(ri["cumA"], ri["cumB"], cfg["az_ipi"])
    ns, es = rotar(rs["cumA"], rs["cumB"], cfg["az_sonda"])
    zmax = max(ri["prof"][-1], rs["prof"][-1])
    cols = st.columns(3)
    for j, (xi, xs, nom) in enumerate([(ni, ns, "Norte"), (ei, es, "Este"),
                                       (np.hypot(ni, ei), np.hypot(ns, es), "Resultante")]):
        trazas = [_traza(xs, rs["prof"], "Sonda manual", "#ff7f0e", 1.5),
                  _traza(xi, ri["prof"], "IPI", "#1f77b4", 2.5)]
        cols[j].plotly_chart(fig_perfil(trazas, f"Acumulado — {nom}", "mm", zmax, simetrico=j < 2),
                             key=f"cmp{j}")
    c1, c2 = st.columns(2)
    c1.metric("IPI — resultante en el tope", f"{np.hypot(ni[0], ei[0]):.2f} mm",
              f"{_fmt(ri['t_base'])} → {_fmt(ri['t_act'])}", delta_color="off")
    c2.metric("Sonda — resultante en el tope", f"{np.hypot(ns[0], es[0]):.2f} mm",
              f"{_fmt(rs['t_base'])} → {_fmt(rs['t_act'])}", delta_color="off")
    st.caption("No se espera que coincidan punto por punto: la sonda lee cada ~0.5 m y el IPI promedia "
               "tramos largos. Sí deberían coincidir la tendencia, la dirección y la profundidad "
               "donde se concentra el movimiento, si los periodos comparados son equivalentes.")


METODOLOGIA = r"""
### Cálculo del desplazamiento (común a IPI y sonda)

1. **Incremental por tramo.** Para cada tramo *i* de longitud $L_i$:
   $$\delta_i = (\sin\theta_{i,\text{actual}} - \sin\theta_{i,\text{base}})\cdot L_i$$
2. **Acumulado (base fija en el fondo).** El desplazamiento en la parte superior del tramo *i* es la suma
   del tramo y de todos los que están debajo:
   $$D_i = \sum_{j \ge i} \delta_j \qquad D_{\text{fondo}} = 0$$
   El perfil tiene un punto más que el número de tramos: el fondo, que es la referencia inmóvil.
3. **Posición absoluta.** Igual que el acumulado, pero con $\sin\theta_\text{actual}$ en lugar de la
   diferencia: representa la forma física del ademe.
4. **Componentes Norte / Este** (B+ a 90° horario de A+, azimut $\alpha$ de A+):
   $$N = A\cos\alpha - B\sin\alpha \qquad E = A\sin\alpha + B\cos\alpha$$
5. **Velocidad.** Pendiente por mínimos cuadrados del acumulado de las lecturas dentro de la ventana
   configurada, en mm/mes (1 mes = 30.44 días).

### Cadena IPI (DT2485)
- Cada nodo mide la inclinación de su tramo; la longitud de cada tramo se define en *Geometría*.
- Control de calidad: se descartan lecturas fuera del rango configurado de |sin θ| y el código de
  falla 0.999998. El filtro de picos (opcional) usa una mediana móvil de 5 lecturas por sensor.
  Los huecos se interpolan **en el tiempo**, máximo 2 lecturas consecutivas.
- Los sensores MEMS pueden presentar deriva de offset con el tiempo y la temperatura; esa deriva
  aparece como movimiento acumulado. Compara con la temperatura en *Desplazamiento vs tiempo*.

### Sonda manual RST
- Lectura combinada por profundidad: $(A_0 - A_{180})/2$, que cancela el offset de la sonda.
- **Checksum** $A_0 + A_{180}$: debe ser casi constante; sirve para detectar lecturas erróneas.
- **Bias shift (opcional):** a cada lectura se le resta el cambio promedio de la zona estable
  (profundidad ≥ la indicada). Solo es válido si esa zona realmente no se mueve.
- No se aplica corrección por espiral (requiere un levantamiento con sensor de espiral).

### Referencias
- ASTM D6230, *Standard Test Method for Monitoring Ground Movement Using Probe-Type Inclinometers*
  (procedimiento de la sonda; el mismo principio de cálculo se aplica a las cadenas IPI).
- Dunnicliff, J., *Geotechnical Instrumentation for Monitoring Field Performance*, Wiley.

### Umbrales de alerta
Los umbrales del semáforo son **configurables** y deben corresponder a los definidos en el plan de
auscultación de la presa o por el especialista geotécnico. Los valores por defecto (0.5 y 2.0 mm/mes)
son solo de referencia.
"""


def detectar_saltos(tiempos, A, B, umbral=0.002, ventana_h=12):
    """Busca cambios bruscos de lectura entre dos lecturas válidas consecutivas de cada sensor.
    Si varios sensores cambian de golpe en la misma ventana de tiempo, se registra un EVENTO:
    típicamente una intervención en el equipo (mover, levantar o reconectar la cadena) y no
    un movimiento del terreno. umbral en sin θ (0.002 ≈ 4 mm en un tramo de 2 m)."""
    N = A.shape[1]
    saltos = []
    falla = np.zeros_like(A, dtype=bool)
    for cod in CODIGOS_FALLA:
        falla |= np.isclose(np.abs(A), cod, atol=5e-7) | np.isclose(np.abs(B), cod, atol=5e-7)
    falla |= ~np.isfinite(A) | ~np.isfinite(B) | (np.abs(A) > 0.5) | (np.abs(B) > 0.5)
    por_nodo = np.zeros(N, int)
    for i in range(N):
        ok = ~falla[:, i]
        if ok.sum() < 3:
            continue
        ti = tiempos[ok]
        dA, dB = np.diff(A[ok, i]), np.diff(B[ok, i])
        mag = np.hypot(dA, dB)
        ruido = np.median(mag) * 1.4826
        lim = max(umbral, 15 * ruido)
        idx = np.where(mag > lim)[0]
        # descartar picos aislados: el cambio debe mantenerse (la lectura siguiente no regresa)
        idx = [j for j in idx if j + 1 >= len(mag) or
               np.hypot(A[ok, i][j + 2] - A[ok, i][j], B[ok, i][j + 2] - B[ok, i][j]) > lim / 2]
        por_nodo[i] = len(idx)
        for j in idx:
            saltos.append({"nodo": i, "antes": ti[j], "despues": ti[j + 1], "dsin": float(mag[j])})
    eventos = []
    if saltos:
        saltos.sort(key=lambda x: x["despues"])
        grupo = [saltos[0]]
        for sl in saltos[1:] + [None]:
            if sl is not None and sl["despues"] - grupo[0]["despues"] <= pd.Timedelta(hours=ventana_h):
                grupo.append(sl)
                continue
            nodos_g = sorted({g["nodo"] for g in grupo})
            if len(nodos_g) >= max(3, int(np.ceil(0.25 * N))):
                eventos.append({
                    "desde": min(g["antes"] for g in grupo),
                    "hasta": max(g["despues"] for g in grupo),
                    "nodos": nodos_g,
                    "max_dsin": max(g["dsin"] for g in grupo),
                })
            grupo = [sl] if sl is not None else []
    return eventos, por_nodo


def _texto_evento(ev, etiquetas, L=2.0):
    hueco = (ev["hasta"] - ev["desde"]) > pd.Timedelta(days=2)
    cuando = (f"entre {_fmt(ev['desde'])} y {_fmt(ev['hasta'])}"
              + (" (periodo sin registros)" if hueco else ""))
    return (f"{cuando}: cambio brusco simultáneo en {len(ev['nodos'])} sensores "
            f"({', '.join(etiquetas[i] for i in ev['nodos'][:6])}{'…' if len(ev['nodos']) > 6 else ''}); "
            f"salto máximo ≈ {ev['max_dsin'] * L * 1000:.0f} mm en un tramo de {L:.1f} m")


# =========================================================
# DIAGNÓSTICO DE SENSORES (ESTADO DE CADA NODO DEL DT2485)
# =========================================================
def diagnosticar(d, dias_recientes=7):
    """Revisa la salud de cada sensor a partir del historial del DT2485.
    Devuelve una tabla por nodo y un resumen general."""
    t, A, B, T = d["tiempos"], d["A"], d["B"], d["temp"]
    N = len(d["nodos"])
    falla = np.zeros_like(A, dtype=bool)
    for cod in CODIGOS_FALLA:
        falla |= np.isclose(np.abs(A), cod, atol=5e-7) | np.isclose(np.abs(B), cod, atol=5e-7)
    falla |= ~np.isfinite(A)
    fin = t[-1]
    rec = t >= fin - pd.Timedelta(days=dias_recientes)
    rec30 = t >= fin - pd.Timedelta(days=30)
    otros_fallan = falla.mean(axis=1)

    eventos, saltos_nodo = detectar_saltos(t, A, B)
    filas, ruidos = [], []
    for i in range(N):
        f = falla[:, i]
        ok = ~f
        s = pd.Series(A[ok, i], index=t[ok])
        # Ruido: dispersión de la diferencia entre lecturas consecutivas (último mes)
        ult = s[s.index >= fin - pd.Timedelta(days=30)]
        ruidos.append(float(ult.diff().std()) if len(ult) > 10 else np.nan)
    ruido_ref = np.nanmedian(ruidos)

    for i, n in enumerate(d["nodos"]):
        f = falla[:, i]
        ok = ~f
        s = pd.Series(A[ok, i], index=t[ok])
        ult_ok = t[ok].max() if ok.any() else pd.NaT
        horas_sin = (fin - ult_ok) / pd.Timedelta(hours=1) if pd.notna(ult_ok) else np.inf
        # ¿Falla solo este sensor o falla junto con los demás?
        propias = (f & (otros_fallan < 0.5)).sum() / max(f.sum(), 1) * 100
        # Picos: lecturas que se salen mucho de la mediana móvil
        med = s.rolling(25, center=True, min_periods=5).median()
        res = (s - med).abs()
        mad = res.median() if len(res) else 0
        picos = int((res > max(20 * 1.4826 * (mad or 0), 0.001)).sum())
        # Lectura congelada: el mismo valor exacto repetido muchas veces seguidas
        rep = (s.diff() == 0).astype(int)
        congelado = int(rep.groupby((rep != rep.shift()).cumsum()).sum().max()) if len(rep) else 0
        temp = T[ok, i] if T is not None else np.array([])
        temp = temp[np.isfinite(temp)]
        tmin, tmax = (float(temp.min()), float(temp.max())) if temp.size else (np.nan, np.nan)
        pct_rec, pct30 = f[rec].mean() * 100, f[rec30].mean() * 100
        ruido_rel = ruidos[i] / ruido_ref if ruido_ref and np.isfinite(ruidos[i]) else np.nan

        motivos = []
        if horas_sin >= 48 or pct_rec >= 80:
            estado = "🔴 Sin comunicación / dañado"
            motivos.append(f"no reporta desde {_fmt(ult_ok)}" if horas_sin >= 48
                           else f"{pct_rec:.0f} % de lecturas fallidas en {dias_recientes} días")
        else:
            estado = "🟢 OK"
        if pct_rec >= 20 and estado.startswith("🟢"):
            estado = "🟡 Revisar"
            motivos.append(f"{pct_rec:.0f} % de fallas en {dias_recientes} días")
        if picos >= 5:
            estado = estado if estado.startswith("🔴") else "🟡 Revisar"
            motivos.append(f"{picos} lecturas erráticas (picos)")
        if np.isfinite(ruido_rel) and ruido_rel >= 3:
            estado = estado if estado.startswith("🔴") else "🟡 Revisar"
            motivos.append(f"ruido {ruido_rel:.1f} veces mayor que el típico de la cadena")
        if congelado >= 48:
            estado = estado if estado.startswith("🔴") else "🟡 Revisar"
            motivos.append(f"lectura congelada ({congelado} lecturas iguales seguidas)")
        if np.isfinite(tmin) and (tmin < -10 or tmax > 60):
            estado = estado if estado.startswith("🔴") else "🟡 Revisar"
            motivos.append(f"temperatura fuera de rango ({tmin:.1f} a {tmax:.1f} °C)")
        if f.any() and pct_rec >= 20:
            motivos.append("fallas propias del sensor" if propias >= 40
                           else "las fallas coinciden con las de otros nodos (causa común)")

        filas.append({
            "Nodo": n,
            "Serie": d["info_sensores"].loc[n, "Serial"] if d.get("info_sensores") is not None
            and "Serial" in d["info_sensores"] else "",
            "Estado": estado,
            "Diagnóstico": "; ".join(motivos) if motivos else "Sin anomalías",
            f"% falla {dias_recientes} días": round(pct_rec, 1),
            "% falla 30 días": round(pct30, 1),
            "% falla total": round(f.mean() * 100, 1),
            "Última lectura válida": _fmt(ult_ok) if pd.notna(ult_ok) else "Nunca",
            "% fallas propias": round(propias, 0),
            "Picos": picos,
            "Saltos": int(saltos_nodo[i]),
            "Ruido relativo": round(ruido_rel, 2) if np.isfinite(ruido_rel) else None,
            "Máx. lecturas congeladas": congelado,
            "Temp. mín (°C)": round(tmin, 1) if np.isfinite(tmin) else None,
            "Temp. máx (°C)": round(tmax, 1) if np.isfinite(tmax) else None,
        })
    tabla = pd.DataFrame(filas)

    cnt = falla.sum(axis=1)
    todos = int((cnt == N).sum())
    resumen = {
        "lecturas": len(t), "inicio": t[0], "fin": fin,
        "con_falla": int((cnt > 0).sum()), "todos_fallan": todos,
        "todos_fallan_rec": int((cnt[rec] == N).sum()), "lecturas_rec": int(rec.sum()),
        "falla": falla,
        "eventos": eventos,
    }
    return tabla, resumen


def posibles_causas(d, tabla, res):
    """Cruza los síntomas del archivo y propone las causas más probables de la falla del equipo.
    Devuelve una lista de causas: nivel (Alta/Media/Baja), evidencia y qué revisar en campo."""
    t, f = d["tiempos"], res["falla"]
    N = f.shape[1]
    fin = t[-1]
    lg = d.get("logger") or {}
    bat = pd.Series(d["bateria"], index=t) if d.get("bateria") is not None else None
    etq = [f"Nodo {n}" for n in d["nodos"]]
    serie = list(tabla["Serie"])
    causas = []

    def agregar(clave, causa, nivel, evidencia, revisar):
        causas.append({"clave": clave, "causa": causa, "nivel": nivel,
                       "evidencia": evidencia, "revisar": revisar})

    # Última lectura válida de cada sensor y sensores muertos (sin dato en las últimas 48 h)
    ult = [t[~f[:, i]].max() if (~f[:, i]).any() else pd.NaT for i in range(N)]
    # Muerto: sin lectura válida en 48 h, o en rojo con fallas propias (no compartidas con la cadena)
    rojo = tabla["Estado"].str.startswith("🔴").to_numpy()
    propias = tabla["% fallas propias"].to_numpy(float)
    muerto = np.array([pd.isna(u) or (fin - u) >= pd.Timedelta(hours=48) for u in ult]) \
        | (rojo & (propias >= 40))

    # Huecos sin registros (el datalogger no grabó)
    paso = pd.Series(t).diff()
    intervalo = paso.median()
    rec_n = d.get("record")
    huecos = []
    for i in np.where(paso > max(intervalo * 6, pd.Timedelta(days=1)))[0]:
        if rec_n is not None and np.isfinite(rec_n[i]) and np.isfinite(rec_n[i - 1]) \
                and rec_n[i] - rec_n[i - 1] > 1:
            continue    # faltan registros descartados (p. ej. reloj erróneo): el logger sí grabó
        huecos.append((t[i - 1], t[i]))

    # ---------- 1. Batería / alimentación ----------
    if bat is not None and bat.notna().any():
        ev = []
        b_ult, b_min = bat.dropna().iloc[-1], bat.min()
        if b_min < 3.0:
            ev.append(f"La batería llegó a {b_min:.2f} V (mínimo registrado).")
        for a, b in huecos:
            antes = bat.loc[:a].dropna().tail(24)
            despues = bat.loc[b:].dropna().head(24)
            if len(antes) and antes.min() < 3.35:
                ev.append(f"Antes de dejar de grabar ({_fmt(a)}) la batería estaba en {antes.min():.2f} V.")
            if len(despues) and despues.min() <= 2.5:
                ev.append(f"Al reanudar ({_fmt(b)}) la batería marcaba {despues.min():.2f} V: estaba agotada.")
        mens = bat.resample("ME").min().dropna()
        if len(mens) >= 3 and mens.iloc[0] - mens.min() > 0.25:
            ev.append(f"El voltaje mínimo mensual bajó de {mens.iloc[0]:.2f} a {mens.min():.2f} V.")
        if b_ult < 3.3:
            ev.append(f"Voltaje actual bajo: {b_ult:.2f} V.")
        if ev:
            if lg.get("intervalo_min") and lg["intervalo_min"] <= 10:
                ev.append(f"El intervalo de lectura es de {lg['intervalo_min']:.0f} min: leer tan seguido "
                          "gasta la batería mucho más rápido que una lectura por hora.")
            subidas = []
            b_d = bat.resample("D").min().dropna()
            for fecha, salto in b_d.diff().items():
                if salto >= 0.3:
                    subidas.append(fecha)
            if subidas:
                ev.append("La batería subió de golpe el " + ", ".join(f"{x:%Y-%m-%d}" for x in subidas)
                          + " (probable cambio de batería).")
            nivel = "Alta" if (b_min < 3.0 or b_ult < 3.3 or len(ev) >= 3) else "Media"
            agregar("bateria", "Batería agotada o alimentación insuficiente", nivel, ev, [
                "Medir el voltaje de la batería con carga (no solo en vacío).",
                f"Reemplazar la batería ({lg.get('bateria_tipo', 'del tipo indicado por RST')}) si está "
                "por debajo de lo especificado o tiene más de un año de uso.",
                "Evaluar ampliar el intervalo de lectura (p. ej. a 1 h) para alargar la vida de la batería.",
                "Revisar terminales y conector de la batería (sulfatación, tornillos flojos)."])

    # ---------- 2. El datalogger dejó de grabar ----------
    largos = [(a, b) for a, b in huecos if b - a >= pd.Timedelta(days=1)]
    if largos:
        ev = [f"Sin registros del {_fmt(a)} al {_fmt(b)} ({(b - a).days} días)." for a, b in largos]
        bat_culpa = any(c["clave"] == "bateria" for c in causas)
        agregar("logger_detenido", "El datalogger dejó de registrar", "Alta" if not bat_culpa else "Media",
                ev + (["Coincide con batería baja: la causa más probable es la batería (ver arriba)."]
                      if bat_culpa else ["No hay evidencia de batería baja: revisar el datalogger."]), [
                "Revisar que el datalogger esté en modo LOGGING después de cada visita.",
                "Verificar la memoria disponible y descargar/limpiar si está llena.",
                "Si se detiene sin batería baja, revisar firmware y estado del equipo con RST."])

    # ---------- 3. Reinicios del datalogger ----------
    wd, bo, po = lg.get("WD", 0), lg.get("BO", 0), lg.get("PO", 0)
    if wd + bo >= 10:
        agregar("reinicios", "Reinicios frecuentes del datalogger", "Media", [
            f"El encabezado registra WD = {wd}, BO = {bo}, PO = {po} (contadores de reinicio del equipo; "
            "BO suele indicar reinicios por voltaje bajo y WD reinicios por bloqueo)."], [
            "Revisar la batería y sus conexiones: los reinicios por voltaje bajo son la causa más común.",
            "Revisar humedad o condensación dentro del gabinete del datalogger.",
            "Consultar con RST el significado exacto de los contadores WD/BO para este firmware."])

    # ---------- 4. Reloj ----------
    if d.get("filas_reloj_malo"):
        agregar("reloj", "Falla del reloj del datalogger", "Media", [
            f"{d['filas_reloj_malo']} lecturas con fecha posterior a la descarga (salto del reloj)."], [
            "Sincronizar la hora del DT2485 con la computadora en cada descarga.",
            "Si el salto se repite, reportarlo a RST (posible falla del reloj interno)."])

    # ---------- 5. Intervención / movimiento de la cadena ----------
    for ev_s in res.get("eventos", []):
        nodos_perdidos = [etq[i] for i in range(N) if pd.notna(ult[i])
                          and abs(ult[i] - ev_s["desde"]) <= pd.Timedelta(hours=12)]
        evid = [_texto_evento(ev_s, etq) + "."]
        if nodos_perdidos:
            evid.append("En ese mismo momento dejaron de responder: " + ", ".join(nodos_perdidos) +
                        ". Probablemente se dañaron o desconectaron durante la maniobra.")
        if bat is not None:
            b0 = bat.loc[:ev_s["desde"]].dropna().tail(1)
            b1 = bat.loc[ev_s["hasta"]:].dropna().head(1)
            if len(b0) and len(b1) and abs(b1.iloc[0] - b0.iloc[0]) >= 0.05:
                evid.append(f"La batería pasó de {b0.iloc[0]:.2f} a {b1.iloc[0]:.2f} V en ese momento "
                            "(alguien intervino el equipo).")
        agregar("intervencion", f"Intervención o movimiento de la cadena ({_fmt(ev_s['hasta'])[:10]})",
                "Alta", evid, [
                    "Revisar la bitácora: mantenimiento, cambio de batería o manipulación de la cadena.",
                    "Verificar que la cadena esté bien colgada (colgador de cuello) y a la profundidad original.",
                    "Revisar los conectores de los sensores que dejaron de responder en ese momento.",
                    "Tomar como lectura BASE una posterior a ese cambio."])

    # ---------- 6. Pérdida de comunicación con toda la cadena ----------
    rec30 = t >= fin - pd.Timedelta(days=30)
    todos = f.all(axis=1)
    frac_todos = todos[rec30].mean() * 100
    ahora_todos = todos[t >= fin - pd.Timedelta(hours=48)].mean() * 100 if len(t) else 0
    bat_ok = bat is None or bat.dropna().iloc[-1] >= 3.3
    if frac_todos >= 10:
        ev = [f"En el {frac_todos:.0f} % de las lecturas de los últimos 30 días no respondió ningún sensor."]
        if ahora_todos >= 90:
            ev.append("Actualmente (últimas 48 h del archivo) no responde ningún sensor.")
        if bat_ok and bat is not None:
            ev.append(f"La batería está en {bat.dropna().iloc[-1]:.2f} V, así que no parece ser alimentación.")
        if bat is not None and todos.any() and (~f.any(axis=1)).any():
            v_falla, v_ok = bat[todos].mean(), bat[~f.any(axis=1)].mean()
            if v_ok - v_falla >= 0.05:
                ev.append(f"Cuando fallan todos, la batería está más baja ({v_falla:.2f} V vs {v_ok:.2f} V).")
        agregar("bus", "Falla de comunicación de toda la cadena (cable principal, conector o datalogger)",
                "Alta" if (frac_todos >= 50 or ahora_todos >= 90) else "Media", ev, [
                    "Revisar el conector entre el cable de señal y el datalogger (humedad, pines doblados, corrosión).",
                    "Revisar el cable de señal en el brocal: cortes, aplastamiento, roedores.",
                    "Desconectar sensor por sensor desde el DT Host para ver si uno dañado bloquea la comunicación de los demás.",
                    "Si con la cadena desconectada el datalogger sigue fallando, revisar el puerto del DT2485."])

    # ---------- 7. Patrón de sensores muertos ----------
    idx_m = np.where(muerto)[0]
    if 0 < len(idx_m) < N:
        vivos = np.where(~muerto)[0]
        if idx_m.min() > vivos.max():
            j = idx_m.min()
            agregar("corte", f"Cable o conector dañado entre {etq[j - 1]} y {etq[j]}", "Alta", [
                f"Dejaron de responder {etq[j]} a {etq[-1]} (todos los que están debajo), "
                f"mientras que de {etq[0]} a {etq[j - 1]} sí responden.",
                "En una cadena conectada en serie, un corte deja sin comunicación a todo lo que está "
                "después del punto dañado."], [
                f"Revisar el conector y el cable entre {etq[j - 1]} y {etq[j]}.",
                "Si la cadena se manipuló, verificar que el conector no se haya zafado."])
        else:
            # Agrupar los sensores muertos por fecha en que se perdieron
            grupos = {}
            for i in idx_m:
                clave = ult[i].floor("D") if pd.notna(ult[i]) else pd.NaT
                grupos.setdefault(clave, []).append(i)
            ev = []
            for fecha, ii in sorted(grupos.items(), key=lambda x: (pd.isna(x[0]), x[0])):
                ev.append(f"{', '.join(etq[i] + ' (' + str(serie[i]) + ')' for i in ii)}: "
                          f"última lectura válida {'nunca' if pd.isna(fecha) else _fmt(ult[ii[0]])}.")
            sup = [i for i in idx_m if i < N // 2]
            ev.append("Hay sensores que siguen respondiendo debajo de los que fallan, así que no es un "
                      "corte del cable: el problema está en esos sensores o en sus conectores.")
            if len(idx_m) >= 2 and len(sup) >= len(idx_m) * 0.6:
                ev.append("La mayoría de los sensores dañados está en la mitad superior del pozo. Los IPI "
                          "están hechos para trabajar sumergidos, así que más que el agua en sí, revisar "
                          "conectores mal acoplados o con el sello dañado (p. ej. tras manipular la cadena) "
                          "y la conexión en el brocal.")
            agregar("sensores", "Sensores dañados o con conector defectuoso", "Alta", ev, [
                "Revisar con el DT Host la respuesta individual de cada sensor señalado.",
                "Inspeccionar los conectores de esos sensores: que estén bien acoplados y asegurados, "
                "sellos (o-rings) limpios y sin daño, pines sin corrosión.",
                "Revisar la conexión del cable de señal en el brocal y el gabinete del datalogger, que no "
                "están hechos para quedar bajo agua.",
                "Solicitar a RST la revisión o reemplazo de los sensores que no respondan."])

    # ---------- 8. Sensores individuales con comportamiento anómalo ----------
    for i, fila in tabla.reset_index(drop=True).iterrows():
        if muerto[i]:
            continue
        ev = []
        if fila["Picos"] >= 5:
            ev.append(f"{fila['Picos']} lecturas erráticas (valores que se salen del rango normal y regresan).")
        if fila["% fallas propias"] >= 40 and fila["% falla 30 días"] >= 20:
            ev.append(f"{fila['% falla 30 días']:.0f} % de fallas en 30 días, la mayoría cuando los demás "
                      "sensores sí responden.")
        rr = fila["Ruido relativo"]
        if rr is not None and pd.notna(rr) and rr >= 3:
            ev.append(f"Ruido {rr:.1f} veces mayor que el típico de la cadena.")
        if fila["Máx. lecturas congeladas"] >= 48:
            ev.append("Repite exactamente la misma lectura muchas veces seguidas (lectura congelada).")
        if ev:
            tmax = fila["Temp. máx (°C)"]
            if tmax is not None and pd.notna(tmax) and tmax >= 38:
                ev.append(f"Su temperatura llega a {tmax:.1f} °C: puede estar expuesto al calor en el brocal, "
                          "lo que también aumenta el ruido.")
            agregar(f"sensor_{fila['Nodo']}",
                    f"Nodo {fila['Nodo']} (serie {fila['Serie']}) con funcionamiento irregular", "Media", ev, [
                        f"Probar el Nodo {fila['Nodo']} individualmente con el DT Host.",
                        "Revisar su conector y el cable en ambos extremos.",
                        "Si las lecturas erráticas continúan, solicitar su revisión a RST."])

    # ---------- 9. Deterioro progresivo ----------
    mensual = pd.Series(f.mean(axis=1), index=t).resample("ME").mean().dropna()
    if len(mensual) >= 4:
        inicio, final = mensual.iloc[:max(2, len(mensual) // 3)].mean(), mensual.iloc[-2:].mean()
        if final >= 0.10 and final >= 3 * max(inicio, 0.01) and not any(
                c["clave"] in ("bus",) and c["nivel"] == "Alta" for c in causas):
            agregar("deterioro", "Deterioro progresivo de las conexiones", "Media", [
                f"Las fallas pasaron de {inicio * 100:.0f} % al inicio del registro a "
                f"{final * 100:.0f} % en los últimos meses.",
                "Un aumento gradual suele deberse a humedad o corrosión en conectores."], [
                "Revisar y limpiar conectores; aplicar protección contra humedad según RST.",
                "Revisar el gabinete del datalogger (sellos, desecante)."])

    # ---------- 10. Fallas a ciertas horas ----------
    por_hora = pd.Series(f.mean(axis=1), index=t).groupby(t.hour).mean()
    if por_hora.max() >= 0.10 and por_hora.max() >= 2 * max(por_hora.min(), 0.01):
        peores = por_hora.sort_values().index[-3:].tolist()
        agregar("hora", "Fallas relacionadas con la hora del día", "Media", [
            f"Las fallas se concentran alrededor de las {', '.join(f'{h}:00' for h in sorted(peores))} h "
            f"({por_hora.max() * 100:.0f} % contra {por_hora.min() * 100:.0f} % en las mejores horas)."], [
            "Revisar condensación en conectores y gabinete (amanecer) o calentamiento (mediodía).",
            "Si el equipo tiene panel solar o radio, revisar su efecto en la alimentación."])

    orden = {"Alta": 0, "Media": 1, "Baja": 2}
    causas.sort(key=lambda c: orden[c["nivel"]])
    return causas


def vista_diagnostico(d, cfg):
    st.subheader("🩺 Diagnóstico de sensores")
    dias = st.select_slider("Periodo reciente a evaluar", options=[1, 3, 7, 15, 30], value=7,
                            format_func=lambda x: f"{x} días")
    tabla, res = diagnosticar(d, dias)
    N = len(tabla)
    rojos = tabla[tabla["Estado"].str.startswith("🔴")]
    amarillos = tabla[tabla["Estado"].str.startswith("🟡")]

    st.caption(f"Archivo del {_fmt(res['inicio'])} al {_fmt(res['fin'])} · {res['lecturas']} registros. "
               f"El diagnóstico se basa en los últimos {dias} días del archivo, no en la fecha de hoy.")
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 Sin comunicación / dañados", len(rojos))
    c2.metric("🟡 Revisar", len(amarillos))
    c3.metric("🟢 OK", N - len(rojos) - len(amarillos))

    # --- Posibles causas ---
    causas = posibles_causas(d, tabla, res)
    st.markdown("#### 🔧 Posibles causas de la falla")
    if not causas:
        st.success("No se detectan síntomas de falla en el equipo durante el periodo del archivo.")
    else:
        st.caption("Ordenadas de más a menos probable según los síntomas del archivo. Es un apoyo para "
                   "orientar la revisión en campo; la confirmación se hace con el equipo en sitio.")
        for c in causas:
            icono = {"Alta": "🔴", "Media": "🟡", "Baja": "⚪"}[c["nivel"]]
            with st.expander(f"{icono} Probabilidad {c['nivel'].lower()}: {c['causa']}",
                             expanded=c["nivel"] == "Alta"):
                st.markdown("**Evidencia en los datos:**\n" + "\n".join(f"- {e}" for e in c["evidencia"]))
                st.markdown("**Qué revisar en campo:**\n" + "\n".join(f"- [ ] {x}" for x in c["revisar"]))
        lista = []
        for c in causas:
            for x in c["revisar"]:
                if x not in lista:
                    lista.append(x)
        texto = (f"LISTA DE REVISIÓN EN CAMPO — {cfg['pozo']} — datalogger "
                 f"{(d.get('logger') or {}).get('serie', '')}\nArchivo hasta {_fmt(res['fin'])}\n\n"
                 + "\n".join(f"[ ] {x}" for x in lista)
                 + "\n\nPOSIBLES CAUSAS:\n"
                 + "\n".join(f"- ({c['nivel']}) {c['causa']}: " + " ".join(c["evidencia"]) for c in causas))
        st.download_button("⬇️ Lista de revisión en campo (.txt)", texto.encode("utf-8"),
                           file_name=f"revision_campo_{cfg['pozo']}_{res['fin']:%Y%m%d}.txt",
                           mime="text/plain")

    # --- Conclusión en palabras ---
    st.markdown("#### ¿Qué está pasando?")
    if len(rojos):
        st.error("**Sensores sin comunicación o dañados:** " + ", ".join(
            f"Nodo {r.Nodo} (serie {r.Serie}): {r.Diagnóstico}" for r in rojos.itertuples()))
    if len(amarillos):
        st.warning("**Sensores a revisar:** " + ", ".join(
            f"Nodo {r.Nodo}: {r.Diagnóstico}" for r in amarillos.itertuples()))
    if not len(rojos) and not len(amarillos):
        st.success("Todos los sensores reportan con normalidad en el periodo evaluado.")
    frac_todos = res["todos_fallan_rec"] / max(res["lecturas_rec"], 1) * 100
    if frac_todos >= 5:
        st.warning(f"En el {frac_todos:.0f} % de las lecturas recientes **fallaron los {N} sensores al "
                   "mismo tiempo**. Cuando todos fallan juntos, la causa suele ser común (alimentación, "
                   "datalogger, cable principal o conector en el brocal), no los sensores.")
    if res["eventos"]:
        etq = [f"N{n}" for n in d["nodos"]]
        st.error("⚡ **Cambios bruscos simultáneos** (varios sensores cambian de golpe al mismo tiempo). "
                 "Casi siempre indican una **intervención en el equipo** (levantar, mover o reconectar la "
                 "cadena) y no movimiento del terreno; si nadie intervino, verificar en campo de inmediato:\n\n"
                 + "\n".join(f"- {_texto_evento(ev, etq)}" for ev in res["eventos"])
                 + "\n\nPara calcular desplazamientos, usa una lectura BASE posterior al último cambio brusco.")
    if d.get("filas_reloj_malo"):
        st.warning(f"🕒 El reloj del datalogger registró {d['filas_reloj_malo']} lecturas con fecha "
                   "imposible (posterior a la descarga). Revisar y sincronizar la hora del DT2485.")

    st.markdown("#### Estado por sensor")
    st.dataframe(tabla, hide_index=True)

    # --- Mapa de fallas: nodos × días ---
    falla_dia = pd.DataFrame(res["falla"], index=d["tiempos"],
                             columns=[f"Nodo {n}" for n in d["nodos"]]).resample("D").mean() * 100
    fig = go.Figure(go.Heatmap(
        z=falla_dia.T.to_numpy(), x=falla_dia.index, y=falla_dia.columns,
        colorscale=[[0, "#2ca02c"], [0.2, "#ffdd57"], [0.6, "#ff7f0e"], [1, "#d62728"]],
        zmin=0, zmax=100, colorbar=dict(title="% falla"),
        hovertemplate="%{y}<br>%{x|%Y-%m-%d}<br>%{z:.0f} % de lecturas fallidas<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Mapa de fallas por día (verde = reporta bien, rojo = no responde)",
                      template="plotly_white", height=420)
    st.plotly_chart(fig, key="diag_mapa")
    st.caption("Una franja horizontal roja = un sensor que dejó de responder. "
               "Una franja vertical roja = todos fallan el mismo día (causa común).")

    # --- Batería ---
    if d.get("bateria") is not None and np.isfinite(d["bateria"]).any():
        bat = pd.Series(d["bateria"], index=d["tiempos"]).resample("D").min()
        figb = go.Figure(_traza(bat.index, bat.to_numpy(), "Batería (mín. diario)", "#1f77b4"))
        figb.update_layout(title="Voltaje de batería del DT2485", yaxis_title="V",
                           template="plotly_white", height=300)
        st.plotly_chart(figb, key="diag_bat")
        st.caption("Las baterías de litio mantienen un voltaje casi constante hasta que se agotan: un "
                   "voltaje estable no garantiza que les quede carga; una caída brusca indica cambio urgente.")

    # --- Serie de un sensor ---
    jn = st.selectbox("Ver lecturas crudas del sensor", list(range(N)),
                      format_func=lambda i: f"Nodo {d['nodos'][i]} — {tabla['Estado'][i]}", key="diag_nodo")
    ok = ~res["falla"][:, jn]
    figs = go.Figure([_traza(d["tiempos"][ok], d["A"][ok, jn], "sin θ A", "#1f77b4", 1, modo="lines")])
    if not d["uniaxial"]:
        figs.add_trace(_traza(d["tiempos"][ok], d["B"][ok, jn], "sin θ B", "#2ca02c", 1, modo="lines"))
    fallas_t = d["tiempos"][~ok]
    if len(fallas_t):
        figs.add_trace(go.Scatter(x=fallas_t, y=np.full(len(fallas_t), np.nanmedian(d["A"][ok, jn])
                                                          if ok.any() else 0),
                                  mode="markers", name="Lectura fallida",
                                  marker=dict(color=COLOR_ACTUAL, symbol="x", size=5)))
    figs.update_layout(title=f"Nodo {d['nodos'][jn]}: lecturas válidas y fallidas",
                       yaxis_title="sin θ", template="plotly_white", height=380)
    st.plotly_chart(figs, key="diag_serie")

    if d.get("info_sensores") is not None:
        with st.expander("📟 Datos de comunicación del datalogger (encabezado del archivo)"):
            st.dataframe(d["info_sensores"].rename_axis("Nodo").reset_index())
            st.markdown("""
| Fila | Qué es | ¿Se puede interpretar? |
|---|---|---|
| **Serial** | Número de serie de cada sensor IPI. | ✅ Sí: identifica físicamente al sensor (compáralo con la ficha de instalación). |
| **MB Addr** | Dirección Modbus del sensor en el cable (1 = el primero que consulta el datalogger). | ✅ Sí: define el orden de los nodos en el archivo. |
| **TR / SR** | El manual de RST los nombra como los dos comandos que el datalogger envía a cada sensor y el número de intentos de cada uno. | ⚠️ Parcial: el manual no explica los valores de estas filas. |
| **Null, Decode, Retry#, RetryValid** | Contadores internos de comunicación (por su nombre: respuestas vacías, respuestas que no se pudieron decodificar, reintentos y reintentos exitosos). | ❌ No documentados por RST. |
| **254** | Valor que aparece en muchas celdas; probablemente significa "sin dato" o un valor tope. | ❌ No documentado. |
""")
            st.caption("Al comparar estos contadores con las fallas reales de cada sensor no se encontró una "
                       "relación confiable (por ejemplo, alternan entre nodos pares e impares sin importar si "
                       "el sensor falla). Por eso la app **no los usa para el diagnóstico**: el diagnóstico se "
                       "basa en las lecturas reales del archivo. Para confirmar un sensor en campo usa la "
                       "función *Verify Nodes* del DT Logger Host o el IPI Utility Software, y si necesitas "
                       "el significado exacto de estas filas, solicítalo al soporte técnico de RST.")

    with st.expander("📘 Criterios del diagnóstico"):
        st.markdown(f"""
- **🔴 Sin comunicación / dañado:** no ha dado una lectura válida en las últimas 48 h del archivo, o
  falló el 80 % o más de las lecturas de los últimos {dias} días.
- **🟡 Revisar:** 20 % o más de fallas recientes, 5 o más lecturas erráticas (picos), ruido 3 veces mayor
  que el típico de la cadena, la misma lectura repetida 48 veces o más (sensor congelado), o temperatura
  fuera de −10 a 60 °C.
- **Fallas propias vs. causa común:** si el sensor falla mientras los demás sí responden, el problema
  está en ese sensor o su conexión; si falla junto con todos, apunta a alimentación, datalogger o cable.
- **Cambio brusco simultáneo:** 3 o más sensores (o la cuarta parte de la cadena) cambian su lectura de
  golpe en menos de 12 h y no regresan. Suele ser una intervención en el equipo; compara con la
  bitácora de campo.
- Un sensor cerca de la superficie puede tener más ruido por los cambios de temperatura del día;
  compáralo con su temperatura antes de darlo por dañado.
""")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Diagnóstico (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"diagnostico_{cfg['pozo']}_{res['fin']:%Y%m%d}.csv", mime="text/csv")


def main():
    st.set_page_config(page_title="IncliAnalysis Suite", layout="wide")
    st.title("📊 IncliAnalysis Suite — Inclinómetros IPI y sonda manual")
    cfg = barra_lateral()

    c = st.columns(4)
    c[0].metric("Pozo", cfg["pozo"])
    c[1].metric("UTM (E / N)", f"{cfg['este']:.1f} / {cfg['norte']:.1f}")
    c[2].metric("Cota de referencia", f"{cfg['cota']:.3f} msnm")
    c[3].metric("Fuente", cfg["modo"].split(" (")[0])
    st.markdown("---")

    if cfg["modo"] == "Diagnóstico de sensores (DT2485)":
        if cfg["archivo_ipi"] is None:
            st.info("👈 Carga el CSV del DT2485 para revisar el estado de cada sensor.")
            return
        try:
            d = _leer_dt2485_cache(cfg["archivo_ipi"].getvalue(), cfg["dayfirst"], VERSION_LECTORES)
        except Exception as e:  # noqa: BLE001
            st.error(f"No se pudo leer el archivo del DT2485: {e}")
            return
        vista_diagnostico(d, cfg)
        return

    cj_ipi = cargar_ipi(cfg) if cfg["archivo_ipi"] is not None else None
    cj_son = cargar_sonda(cfg) if cfg["archivos_sonda"] else None

    if cfg["modo"] == "Inclinómetro IPI (DT2485)":
        if cj_ipi is None:
            st.info("👈 Carga el CSV del DT2485 en la barra lateral.")
        else:
            vista_individual(cj_ipi, cfg["az_ipi"], cfg, "ipi", es_sonda=False)
    elif cfg["modo"] == "Sonda manual RST":
        if cj_son is None:
            st.info("👈 Carga uno o varios CSV de la sonda (uno por fecha de lectura).")
        else:
            if len(cj_son["tiempos"]) < 2:
                st.info("Con una sola lectura solo se puede ver la posición absoluta. "
                        "Carga al menos dos fechas para calcular desplazamientos.")
            vista_individual(cj_son, cfg["az_sonda"], cfg, "son", es_sonda=True)
    else:
        if cj_ipi is None or cj_son is None:
            st.info("👈 Para comparar, carga el CSV del DT2485 y los CSV de la sonda del mismo pozo.")
        else:
            vista_comparacion(cj_ipi, cj_son, cfg)

if __name__ == "__main__":
    main()
