import json
import math
import os
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

from ecg import rrprocess   # même processus RR que l'ECG (variabilité de la fréquence cardiaque)

r'''
Implémentation de abpsyn —— courbe de pression artérielle invasive synthétique
(ABP, « arterial blood pressure », comme celle d'un cathéter artériel radial en réanimation)
Écrit sur le modèle de ecgsyn :

function [p, imarks] = abpsyn(sfabp, N, anoise, hrmean, hrstd, lfhfratio, sfint,
                              sys, dia, lvet, peakfrac, notch, tau, zc, regurg,
                              ppv, fresp, damping, fn, seed)

Sorties :
p:        pression artérielle (mmHg), un élément par échantillon
imarks:   tableau de même longueur que p, qui marque les points clés de chaque battement :
          0 = pied de l'onde (pression diastolique, début de l'éjection)
          1 = pic systolique
          2 = incisure dicrote (fermeture de la valve aortique)
          3 = onde dicrote (rebond après l'incisure)
          -1 = point ordinaire

Entrées :
sfabp:    fréquence d'échantillonnage de la sortie (Hz)
N:        nombre de battements cardiaques
anoise:   amplitude du bruit additif uniforme (mmHg)
hrmean:   fréquence cardiaque moyenne (battements/minute)
hrstd:    écart-type de la fréquence cardiaque
lfhfratio:rapport LF/HF de la variabilité cardiaque (voir rrprocess dans ecg.py)
sfint:    fréquence d'échantillonnage interne, multiple entier de sfabp
sys:      pression systolique visée (mmHg), normale ~120
dia:      pression diastolique visée (mmHg), normale ~80
lvet:     durée d'éjection ventriculaire à 60 bpm (s), ~0,33 ; elle varie avec sqrt(RR)
peakfrac: position du pic de débit dans l'éjection (0~1), ~0,3 en temps normal ;
          plus grande = montée lente (rétrécissement aortique : « pulsus tardus »)
notch:    profondeur de l'incisure dicrote (0 = absente)
tau:      constante de temps de la décroissance diastolique = R*C (s), ~1,5 ;
          plus petite = artères plus rigides ou vasodilatation
zc:       impédance caractéristique de l'aorte (rapportée à R), rend la montée plus raide
regurg:   fuite diastolique (0~1), simule une insuffisance aortique
ppv:      variation respiratoire de la pression pulsée (%), « Pulse Pressure Variation » ;
          > 13 % suggère une hypovolémie (patient répondeur au remplissage)
fresp:    fréquence respiratoire (Hz), 0,2 Hz = 12 cycles/minute
damping:  coefficient d'amortissement du capteur (ζ), optimal ~0,6~0,7 ;
          < 0,4 = ligne sous-amortie (systole surestimée), > 1 = ligne sur-amortie
fn:       fréquence propre du système cathéter + capteur (Hz)
seed:     graine aléatoire ; une fois fixée, la courbe ne saute pas quand on bouge les curseurs

Principe du modèle (modèle de Windkessel à 3 éléments) :

   débit cardiaque Q(t) ──> [ Zc ] ──┬──> pression P
                                     │
                                  [R]  [C]     C dPc/dt = Q - Pc/R
                                     │         P = Pc + Zc*Q
                                    ─┴─

   - pendant l'éjection (systole), le ventricule envoie un débit Q > 0 ;
   - à la fermeture de la valve aortique, un bref reflux crée l'incisure dicrote ;
   - pendant la diastole, Q = 0 et la pression décroît exponentiellement (constante tau).

Forme d'un battement :

  P |        1 pic systolique
    |       /\
    |      /  \  2 incisure
    |     /    \/\ 3 onde dicrote
    |    /        \___
    |   /             \____
    |__0 pied              \__0 (battement suivant)
    +------------------------------> t
       |<-systole->|<-- diastole -->|
'''


def beat_durations(N, hrmean, hrstd, lfhfratio):
    '''
    Durée (s) de chaque battement, à partir du processus RR de ecg.py.
    rrprocess donne une série RR échantillonnée à 1 Hz ; on lit la valeur
    au moment où commence chaque battement.
    '''
    rrmean = 60 / hrmean
    Nrr = 2 ** max(2, math.ceil(np.log2(N * rrmean * 1.5 + 2)))
    rr0 = rrprocess(0.1, 0.25, 0.01, 0.01, lfhfratio, hrmean, hrstd, 1, Nrr)
    T = np.empty(N)
    t = 0.0
    for k in range(N):
        T[k] = np.interp(t, np.arange(Nrr), rr0)
        t += T[k]
    return np.clip(T, 0.25, 3.0)


def local_min(x, i0, i1):
    '''Premier minimum local de x dans [i0, i1), ou None s'il n'y en a pas'''
    i0 = max(i0, 1)
    i1 = min(i1, len(x) - 1)
    for i in range(i0, i1):
        if x[i] <= x[i - 1] and x[i] < x[i + 1]:
            return i
    return None


def abpsyn(sfabp=250,
           N=10,
           anoise=0,
           hrmean=75,
           hrstd=1,
           lfhfratio=0.6,
           sfint=1000,
           sys=120,
           dia=80,
           lvet=0.33,
           peakfrac=0.3,
           notch=0.6,
           tau=1.5,
           zc=0.08,
           regurg=0.0,
           ppv=5,
           fresp=0.2,
           damping=0.65,
           fn=20,
           seed=None):

    # vérifier que sfint est un multiple entier de sfabp (comme dans ecgsyn)
    q = int(round(sfint / sfabp))
    if q * sfabp != sfint:
        print('sfint must be integer multiple of sfabp')
        return

    if seed is not None:
        np.random.seed(seed)    # rrprocess utilise np.random
    N = int(N)
    dia = min(dia, sys - 5)     # la diastolique doit rester sous la systolique

    # ---------- 1. Durée de chaque battement ----------
    T = beat_durations(N, hrmean, hrstd, lfhfratio)
    starts = np.concatenate(([0.0], np.cumsum(T)[:-1]))
    Ts = np.minimum(lvet * np.sqrt(T), 0.6 * T)       # durée de la systole

    # ---------- 2. Débit éjecté par le ventricule Q(t) ----------
    dt = 1 / sfint
    n = int(np.floor(np.sum(T) * sfint))
    t = np.arange(n) * dt
    Q = np.zeros(n)

    # exposant qui place le pic de sin(pi * x^a) en x = peakfrac
    a = np.log(0.5) / np.log(np.clip(peakfrac, 0.05, 0.95))

    for k in range(N):
        beat = (t >= starts[k]) & (t < starts[k] + T[k])
        tb = t[beat] - starts[k]
        # volume d'éjection modulé par la respiration (origine de la PPV)
        sv = 1 + (ppv / 200) * np.sin(2 * np.pi * fresp * starts[k])

        qk = np.zeros(len(tb))
        ej = tb < Ts[k]
        qk[ej] = np.sin(np.pi * (tb[ej] / Ts[k]) ** a)                     # éjection
        qk -= notch * 0.5 * np.exp(-0.5 * ((tb - Ts[k] - 0.015) / 0.012) ** 2)  # reflux bref -> incisure
        di = tb >= Ts[k]
        qk[di] -= regurg * 0.4 * np.exp(-(tb[di] - Ts[k]) / 0.25)          # fuite aortique
        Q[beat] = sv * qk

    # ---------- 3. Windkessel à 3 éléments ----------
    # C dPc/dt = Q - Pc/R, résolu exactement pas à pas par un filtre du 1er ordre :
    # Pc[i] = alpha * Pc[i-1] + R * (1 - alpha) * Q[i]
    R = 1.0
    alpha = np.exp(-dt / tau)
    b_wk, a_wk = [R * (1 - alpha)], [1, -alpha]
    # Valeur initiale en régime établi : on cherche Pc0 tel que le premier battement,
    # s'il se répétait, finisse à la même valeur qu'au départ (pas de dérive au début).
    # Système linéaire : Pc_fin = alpha^L * Pc0 + Pc_fin(départ à 0)  =>  Pc0 = Pc_fin(0) / (1 - alpha^L)
    L = int(T[0] * sfint)
    forced = signal.lfilter(b_wk, a_wk, Q[:L])[-1]
    Pc0 = forced / (1 - alpha ** L)
    Pc, _ = signal.lfilter(b_wk, a_wk, Q, zi=[alpha * Pc0])
    P = Pc + zc * Q

    # ---------- 4. Mise à l'échelle vers sys / dia (comme ecgsyn le fait en mV) ----------
    bidx = (starts * sfint).astype(int)
    bend = np.append(bidx[1:], n)
    pmax = np.median([P[i:j].max() for i, j in zip(bidx, bend)])
    pmin = np.median([P[i:j].min() for i, j in zip(bidx, bend)])
    P = dia + (P - pmin) * (sys - dia) / (pmax - pmin)

    # ---------- 5. Réponse du capteur (système masse-ressort du 2e ordre) ----------
    # H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
    wn = 2 * np.pi * fn
    bz, az = signal.bilinear([wn ** 2], [1, 2 * damping * wn, wn ** 2], fs=sfint)
    Pm, _ = signal.lfilter(bz, az, P, zi=signal.lfilter_zi(bz, az) * P[0])

    # ---------- 6. Sous-échantillonnage vers sfabp ----------
    p = Pm[::q]
    m = len(p)

    # ---------- 7. Repérage des points clés ----------
    imarks = -np.ones(m, dtype=int)
    for k in range(N):
        s = int(starts[k] * sfabp)
        e = min(int((starts[k] + T[k]) * sfabp), m)
        ts = int(Ts[k] * sfabp)
        if e - s < 4:
            continue

        # 0 : pied = minimum autour du début du battement
        i0 = max(s - int(0.05 * sfabp), 0)
        i1 = min(s + int(0.10 * sfabp), m)
        foot = i0 + int(np.argmin(p[i0:i1]))
        imarks[foot] = 0

        # 1 : pic systolique = maximum pendant l'éjection
        i1 = min(s + ts + int(0.03 * sfabp), m)
        peak = s + int(np.argmax(p[s:i1]))
        imarks[peak] = 1

        # 2 et 3 : incisure (minimum local) puis onde dicrote (maximum qui suit)
        if notch > 0:
            nt = local_min(p, s + ts - int(0.03 * sfabp), s + ts + int(0.08 * sfabp))
            if nt is not None:
                imarks[nt] = 2
                j1 = min(nt + int(0.12 * sfabp), m)
                if j1 > nt + 1:
                    imarks[nt + int(np.argmax(p[nt:j1]))] = 3

    # ---------- 8. Bruit de mesure uniforme (comme dans ecgsyn) ----------
    eta = 2 * np.random.rand(m) - 1
    p = p + anoise * eta

    return (p, imarks)


MARK_COLORS = ["#2878B5", "#D62728", "#2CA02C", "#9467BD"]
MARK_LABELS = ["Diastolic (foot)", "Systolic peak", "Dicrotic notch", "Dicrotic wave"]


def monitor_readings(t, p, imarks):
    '''
    Comme un moniteur : SYS/DIA (PAM), fréquence cardiaque et PPV.
    Renvoie un dictionnaire de nombres (None si la valeur n'est pas mesurable).
    '''
    t, p, imarks = np.asarray(t), np.asarray(p), np.asarray(imarks)
    feet = np.where(imarks == 0)[0]
    peaks = np.where(imarks == 1)[0]
    readings = {"sys": None, "dia": None, "map": None, "hr": None, "ppv": None}
    if len(feet) < 2 or len(peaks) < 1:
        return readings

    readings["sys"] = float(np.mean(p[peaks]))
    readings["dia"] = float(np.mean(p[feet]))
    # PAM = moyenne de la pression sur des battements complets
    readings["map"] = float(np.mean(p[feet[0]:feet[-1]]))
    readings["hr"] = float(60 / np.mean(np.diff(t[feet])))

    # pression pulsée de chaque battement : pic - pied qui le précède
    pp = []
    for pk in peaks:
        before = feet[feet < pk]
        if len(before) > 0:
            pp.append(p[pk] - p[before[-1]])
    if len(pp) >= 2:
        pp = np.array(pp)
        readings["ppv"] = float(100 * (pp.max() - pp.min()) / ((pp.max() + pp.min()) / 2))
    return readings


def format_monitor(readings):
    '''Texte affiché dans l'encadré noir façon moniteur'''
    r = readings
    if r["sys"] is None:
        return "ART   ---/---\n      (---)\nHR     -- /min\nPPV    -- %"
    ppv_txt = f"{r['ppv']:4.0f}" if r["ppv"] is not None else "  --"
    return (f"ART  {r['sys']:3.0f}/{r['dia']:<3.0f}\n"
            f"      ({r['map']:3.0f})\n"
            f"HR   {r['hr']:4.0f} /min\n"
            f"PPV  {ppv_txt} %")


def main():
    sfabp = 250
    p, marks = abpsyn(sfabp=sfabp, N=6, seed=0)
    t = np.arange(len(p)) / sfabp

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(t, p, color="#C0392B", linewidth=1.6, label="ABP")
    for i in range(4):
        idx = np.where(marks == i)[0]
        ax.scatter(t[idx], p[idx], color=MARK_COLORS[i], s=25,
                   zorder=5, label=MARK_LABELS[i])

    ax.set_title("Synthetic Arterial Blood Pressure", fontsize=17,
                 fontweight="bold", pad=15)
    ax.set_xlabel("Time (seconds)", fontsize=12)
    ax.set_ylabel("Pressure (mmHg)", fontsize=12)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(40, 160)
    ax.grid(color="#DDDDDD", linewidth=0.5)
    ax.legend(loc="upper right", ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig("synthetic_ABP.png", dpi=300, bbox_inches="tight")


def calc_N(hrmean, time_to_draw):
    # quelques battements de plus pour remplir la fenêtre même si le cœur ralentit
    return max(int(np.ceil(hrmean / 60 * time_to_draw * 1.3)) + 2, 3)


# Paramètres prédéfinis pour des situations cliniques courantes
PRESETS = {
    "Normal": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                   tau=1.5, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Hypertension": dict(hrmean=80, sys=170, dia=100, peakfrac=0.3, notch=0.5,
                         tau=1.8, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Hypovolemic shock": dict(hrmean=120, sys=85, dia=55, peakfrac=0.3, notch=0.3,
                              tau=1.0, regurg=0.0, ppv=22, damping=0.65, fn=20),
    "Aortic stenosis": dict(hrmean=70, sys=105, dia=80, peakfrac=0.6, notch=0.15,
                            tau=1.5, regurg=0.0, ppv=5, damping=0.65, fn=20),
    "Aortic regurgitation": dict(hrmean=80, sys=160, dia=45, peakfrac=0.25, notch=0.1,
                                 tau=1.2, regurg=0.6, ppv=5, damping=0.65, fn=20),
    "Underdamped line": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                             tau=1.5, regurg=0.0, ppv=5, damping=0.12, fn=8),
    "Overdamped line": dict(hrmean=75, sys=120, dia=80, peakfrac=0.3, notch=0.6,
                            tau=1.5, regurg=0.0, ppv=5, damping=1.5, fn=8),
}


# ======================================================================
# API : fonctions utilisables sans interface graphique
# (appelées par l'interface matplotlib ci-dessous ET par le back-end FastAPI)
# ======================================================================

# Paramètres par défaut d'une simulation
DEFAULT_PARAMS = {
    "time_to_draw": 8,
    "sfabp": 250,
    "hrmean": 75,
    "hrstd": 1.0,
    "sys": 120,
    "dia": 80,
    "ppv": 5,
    "peakfrac": 0.3,
    "notch": 0.6,
    "tau": 1.5,
    "regurg": 0.0,
    "damping": 0.65,
    "fn": 20,
    "rr_resp": 12,
    "anoise": 0.0,
    "seed": 0,
}

# Paramètres réglables : libellé et bornes (utilisés pour les curseurs,
# côté matplotlib comme côté Vue). Les 7 premiers = colonne de gauche.
PARAM_SPECS = {
    "time_to_draw": {"label": "Window (s)", "min": 2, "max": 30},
    "hrmean": {"label": "Heart rate (BPM)", "min": 30, "max": 180},
    "hrstd": {"label": "HR std (BPM)", "min": 0, "max": 10},
    "sys": {"label": "Systolic (mmHg)", "min": 60, "max": 220},
    "dia": {"label": "Diastolic (mmHg)", "min": 20, "max": 130},
    "ppv": {"label": "Resp. PPV (%)", "min": 0, "max": 40},
    "rr_resp": {"label": "Resp. rate (/min)", "min": 6, "max": 40},
    "peakfrac": {"label": "Upstroke delay", "min": 0.1, "max": 0.8},
    "notch": {"label": "Dicrotic notch depth", "min": 0, "max": 1.5},
    "tau": {"label": "Diastolic decay RC (s)", "min": 0.3, "max": 4},
    "regurg": {"label": "Aortic regurgitation", "min": 0, "max": 1},
    "damping": {"label": "Line damping ζ", "min": 0.05, "max": 2},
    "fn": {"label": "Line natural freq (Hz)", "min": 4, "max": 40},
    "anoise": {"label": "Noise (mmHg)", "min": 0, "max": 5},
}

INT_PARAMS = {"sfabp", "seed"}


def check_params(params=None):
    '''
    Complète les paramètres donnés avec les valeurs par défaut et les vérifie.
    Lève ValueError si un paramètre est inconnu ou hors bornes.
    '''
    p = dict(DEFAULT_PARAMS)
    for name, value in (params or {}).items():
        if name not in DEFAULT_PARAMS:
            raise ValueError(f"Paramètre inconnu : {name}")
        value = int(value) if name in INT_PARAMS else float(value)
        spec = PARAM_SPECS.get(name)
        if spec and not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name} doit être entre {spec['min']} et {spec['max']}")
        p[name] = value
    if p["sfabp"] <= 0:
        raise ValueError("sfabp doit être > 0")
    if p["sys"] <= p["dia"]:
        raise ValueError("sys doit être supérieure à dia")
    return p


def generate_abp(params=None):
    '''
    Fonction principale : paramètres -> données de pression artérielle.

    params : dictionnaire (partiel ou complet) de paramètres, voir DEFAULT_PARAMS.
    Renvoie un dictionnaire directement sérialisable en JSON :
        signal      : "abp"
        params      : paramètres complets utilisés
        readings    : valeurs lues comme sur un moniteur (sys, dia, map, hr, ppv)
        t           : temps (s)
        p           : pression (mmHg)
        marks       : marqueur de chaque échantillon (-1, 0, 1, 2, 3)
        mark_labels : nom des marqueurs 0..3
    '''
    prm = check_params(params)
    p, marks = abpsyn(
        sfabp=prm["sfabp"],
        N=calc_N(prm["hrmean"], prm["time_to_draw"]),
        anoise=prm["anoise"],
        hrmean=prm["hrmean"],
        hrstd=prm["hrstd"],
        sys=prm["sys"],
        dia=prm["dia"],
        peakfrac=prm["peakfrac"],
        notch=prm["notch"],
        tau=prm["tau"],
        regurg=prm["regurg"],
        ppv=prm["ppv"],
        damping=prm["damping"],
        fn=prm["fn"],
        fresp=prm["rr_resp"] / 60,
        seed=prm["seed"],
    )
    t = np.arange(len(p)) / prm["sfabp"]

    # On ne garde que la fenêtre demandée
    keep = t <= prm["time_to_draw"]
    t, p, marks = t[keep], p[keep], marks[keep]

    return {
        "signal": "abp",
        "params": prm,
        "readings": monitor_readings(t, p, marks),
        "t": np.round(t, 4).tolist(),
        "p": np.round(p, 3).tolist(),
        "marks": marks.tolist(),
        "mark_labels": MARK_LABELS,
    }


def export_abp(data, fmt="csv"):
    '''
    Convertit les données renvoyées par generate_abp() en texte exportable.
    fmt = "csv"  : une ligne par échantillon (time_s, pressure_mmHg, mark)
    fmt = "json" : paramètres + mesures + échantillons
    '''
    if fmt == "csv":
        lines = ["time_s,pressure_mmHg,mark"]
        for t, p, mk in zip(data["t"], data["p"], data["marks"]):
            label = data["mark_labels"][mk] if mk >= 0 else ""
            lines.append(f"{t},{p},{label}")
        return "\n".join(lines) + "\n"
    if fmt == "json":
        content = dict(data)
        content["exported_at"] = datetime.now().isoformat(timespec="seconds")
        return json.dumps(content, indent=2, ensure_ascii=False)
    raise ValueError(f"Format inconnu : {fmt} (csv ou json)")


def save_abp(data, folder="exports", formats=("csv", "json")):
    '''Enregistre les données dans des fichiers horodatés ; renvoie les chemins créés'''
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = []
    for fmt in formats:
        path = os.path.join(folder, f"abp_{stamp}.{fmt}")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(export_abp(data, fmt))
        paths.append(path)
    return paths


# ======================================================================
# Interface interactive matplotlib
# ======================================================================

def interactive_abp():

    from matplotlib.widgets import Slider, Button, RadioButtons

    # ----------------------------------
    # Initial parameters
    # ----------------------------------

    params = dict(DEFAULT_PARAMS)
    state = {"busy": False,   # suspend le rafraîchissement pendant un réglage groupé
             "data": None}    # dernières données générées (pour l'export)

    def generate():
        data = generate_abp(params)
        state["data"] = data
        return (np.asarray(data["t"]), np.asarray(data["p"]),
                np.asarray(data["marks"]))

    t, p, marks = generate()

    # ----------------------------------
    # Figure
    # ----------------------------------

    fig, ax = plt.subplots(figsize=(15, 8.5))
    plt.subplots_adjust(left=0.08, bottom=0.50, right=0.78, top=0.90)
    fig.suptitle("Interactive Arterial Blood Pressure Simulator",
                 fontsize=18, fontweight="bold")

    line, = ax.plot(t, p, color="#C0392B", linewidth=1.6)
    ax.set_title("Synthetic invasive arterial pressure (ABP)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pressure (mmHg)")
    ax.grid(color="#DDDDDD", linewidth=0.5)

    markers = []
    for i in range(4):
        idx = np.where(marks == i)[0]
        markers.append(ax.scatter(t[idx], p[idx], color=MARK_COLORS[i],
                                  s=25, zorder=5, label=MARK_LABELS[i]))
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    # Affichage façon moniteur (rouge = pression artérielle, comme en réanimation)
    monitor = fig.text(
        0.81, 0.73, "", fontsize=15, family="monospace",
        color="#FF4C4C", fontweight="bold",
        bbox=dict(facecolor="black", edgecolor="#555555",
                  boxstyle="round,pad=0.6"),
    )

    # ----------------------------------
    # Sliders
    # ----------------------------------

    sliders = {}

    def create_slider(name, label, position, minimum, maximum):
        slider_ax = fig.add_axes(position)
        sliders[name] = Slider(slider_ax, label, minimum, maximum,
                               valinit=params[name])

    names = list(PARAM_SPECS)
    left_col, right_col = names[:7], names[7:]

    for row, name in enumerate(left_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.14, 0.41 - row * 0.05, 0.28, 0.026],
                      spec["min"], spec["max"])
    for row, name in enumerate(right_col):
        spec = PARAM_SPECS[name]
        create_slider(name, spec["label"], [0.64, 0.41 - row * 0.05, 0.28, 0.026],
                      spec["min"], spec["max"])

    # ----------------------------------
    # Update
    # ----------------------------------

    def redraw():
        try:
            t, p, marks = generate()
            line.set_data(t, p)
            for i in range(4):
                idx = np.where(marks == i)[0]
                markers[i].set_offsets(
                    np.column_stack((t[idx], p[idx]))
                    if len(idx) > 0 else np.empty((0, 2))
                )
            ax.set_xlim(0, params["time_to_draw"])
            ax.set_ylim(max(0, p.min() - 15), p.max() + 25)
            monitor.set_text(format_monitor(state["data"]["readings"]))
            fig.canvas.draw_idle()
        except Exception as e:
            print("ABP generation error:", e)

    def update(value):
        if state["busy"]:
            return
        for name in sliders:
            params[name] = sliders[name].val
        redraw()

    for slider in sliders.values():
        slider.on_changed(update)

    def set_many(values):
        state["busy"] = True
        for name, v in values.items():
            sliders[name].set_val(v)
        state["busy"] = False
        update(None)

    # ----------------------------------
    # Presets
    # ----------------------------------

    fig.text(0.81, 0.665, "Clinical presets", fontsize=14, fontweight="bold")
    radio_ax = fig.add_axes([0.81, 0.445, 0.185, 0.215])
    n_presets = len(PRESETS)
    radio = RadioButtons(radio_ax, list(PRESETS.keys()),
                         label_props={"fontsize": [13] * n_presets},
                         radio_props={"s": [160] * n_presets})
    radio.on_clicked(lambda label: set_many(PRESETS[label]))

    # ----------------------------------
    # Buttons
    # ----------------------------------

    reset_button = Button(fig.add_axes([0.81, 0.04, 0.07, 0.05]), "Reset")

    def reset(event):
        state["busy"] = True
        for s in sliders.values():
            s.reset()
        state["busy"] = False
        update(None)

    reset_button.on_clicked(reset)

    new_button = Button(fig.add_axes([0.89, 0.04, 0.09, 0.05]), "New beats")

    def new_beats(event):
        params["seed"] += 1
        redraw()

    new_button.on_clicked(new_beats)

    export_button = Button(fig.add_axes([0.69, 0.04, 0.11, 0.05]), "Export data")
    export_msg = fig.text(0.08, 0.055, "", fontsize=9, color="#2CA02C")

    def export(event):
        try:
            paths = save_abp(state["data"])
            export_msg.set_color("#2CA02C")
            export_msg.set_text("Exported: " + "  |  ".join(paths))
        except Exception as e:
            export_msg.set_color("#D62728")
            export_msg.set_text(f"Export error: {e}")
        fig.canvas.draw_idle()

    export_button.on_clicked(export)

    # ----------------------------------
    # Afficher / cacher les points de contrôle des courbes
    # ----------------------------------

    points_button = Button(fig.add_axes([0.57, 0.04, 0.11, 0.05]), "Hide points")

    def toggle_points(event):
        visible = not markers[0].get_visible()
        for m in markers:
            m.set_visible(visible)
        ax.get_legend().set_visible(visible)   # la légende ne décrit que les points
        points_button.label.set_text("Hide points" if visible else "Show points")
        fig.canvas.draw_idle()

    points_button.on_clicked(toggle_points)

    redraw()
    plt.show()


if __name__ == "__main__":
    interactive_abp()
