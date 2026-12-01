import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import ifft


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
anoise:   imprécision biologique (mmHg) : variabilité du volume et de la durée d'éjection
          battement par battement + dérives lentes de la pression. Ce n'est PAS du bruit
          électronique : aucun bruit blanc n'est ajouté au signal du capteur.
hrmean:   fréquence cardiaque moyenne (battements/minute)
hrstd:    écart-type de la fréquence cardiaque
lfhfratio:rapport LF/HF de la variabilité cardiaque (voir rrprocess ci-dessus)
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
preset:   nom d'un preset clinique de PRESETS (« Normal » par défaut) ; les arguments
          explicites passés à abpsyn l'emportent sur le preset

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

def rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sfrr, n, rng=None):
    '''
    Série RR synthétique (modèle de McSharry et al. 2003, repris de ecgsyn) :
    spectre = deux gaussiennes (LF ~ 0,1 Hz ondes de Mayer, HF ~ 0,25 Hz respiration),
    phases aléatoires, retour au temps par FFT inverse.
    Copie autonome : ce fichier ne dépend plus de ecgsyn.py / main.py.
    '''
    if rng is None:
        rng = np.random.default_rng()
    w1, w2 = 2 * np.pi * flo, 2 * np.pi * fhi
    c1, c2 = 2 * np.pi * flostd, 2 * np.pi * fhistd
    sig2 = 1
    sig1 = lfhfratio
    rrmean = 60 / hrmean
    rrstd = 60 * hrstd / (hrmean * hrmean)

    df = sfrr / n
    w = np.arange(0, n) * 2 * np.pi * df
    Hw1 = sig1 * np.exp(-0.5 * ((w - w1) / c1) ** 2) / np.sqrt(2 * np.pi * c1 ** 2)
    Hw2 = sig2 * np.exp(-0.5 * ((w - w2) / c2) ** 2) / np.sqrt(2 * np.pi * c2 ** 2)
    Hw = Hw1 + Hw2
    Hw0 = np.concatenate((Hw[:n // 2], Hw[n // 2 - 1::-1]))     # spectre symétrique
    Sw = sfrr / 2 * np.sqrt(Hw0)

    ph0 = 2 * np.pi * rng.random(n // 2 - 1)
    ph = np.concatenate(([0], ph0, [0], -ph0[::-1]))
    x = np.real(ifft(Sw * np.exp(1j * ph))) / n

    return rrmean + x * (rrstd / np.std(x))


def beat_durations(N, hrmean, hrstd, lfhfratio, rng=None):
    '''
    Durée (s) de chaque battement, à partir du processus RR (rrprocess, ci-dessus).
    rrprocess donne une série RR échantillonnée à 1 Hz ; on lit la valeur
    au moment où commence chaque battement.
    '''
    rrmean = 60 / hrmean
    Nrr = 2 ** max(2, math.ceil(np.log2(N * rrmean * 1.5 + 2)))
    rr0 = rrprocess(0.1, 0.25, 0.01, 0.01, lfhfratio, hrmean, hrstd, 1, Nrr, rng)
    T = np.empty(N)
    t = 0.0
    for k in range(N):
        T[k] = np.interp(t, np.arange(Nrr), rr0)
        t += T[k]
    return np.clip(T, 0.25, 3.0)


def smooth_noise(rng, n, fs, fc, burn_s=8.0):
    '''
    Bruit gaussien passe-bas (coupure fc, Hz), d'écart-type 1.
    Un tirage de 'burn_s' secondes est jeté pour éviter le transitoire du filtre.
    Utilisé pour les dérives lentes de la pression : variations physiologiques,
    pas du bruit électronique.
    '''
    nb = int(burn_s * fs)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    x = signal.sosfilt(sos, rng.standard_normal(n + nb))[nb:]
    return x / (np.std(x) + 1e-12)


def local_min(x, i0, i1):
    '''Premier minimum local de x dans [i0, i1), ou None s'il n'y en a pas'''
    i0 = max(i0, 1)
    i1 = min(i1, len(x) - 1)
    for i in range(i0, i1):
        if x[i] <= x[i - 1] and x[i] < x[i + 1]:
            return i
    return None


EJECTION_SHARPNESS = 2.5   # A+B de la forme beta : plus grand = éjection plus resserrée

# ----------------------------------------------------------------------
# Valeurs par défaut et presets (équivalent des ti/ai/bi par défaut d'ecgsyn)
# ----------------------------------------------------------------------
# Paramètres « physiologiques » : ceux qu'un preset peut modifier.
ABP_DEFAULTS = dict(hrmean=75, hrstd=1.0, lfhfratio=0.6,
                    sys=120, dia=80,
                    lvet=0.33, peakfrac=0.17, notch=0.6, tau=2.5, zc=0.03,
                    regurg=0.0, ppv=5, damping=0.65, fn=20)

# Chaque preset ne liste que ce qui diffère de ABP_DEFAULTS (= « Normal »).
PRESETS = {
    "Normal": dict(),
    # vasoconstriction : pic plus pointu, pente diastolique oblique, incisure haute (Fig. 6.6A)
    "Hypertension": dict(hrmean=80, sys=170, dia=100, notch=0.5, tau=3.5),
    # hypovolémie : onde rétrécie et pointue, surface et amplitude diminuées (Fig. 6.6C)
    "Hypovolemic shock": dict(hrmean=120, sys=85, dia=55, notch=0.3, tau=1.8,
                              lvet=0.26, peakfrac=0.15, ppv=22),
    # vasoplégie : pic émoussé, pente diastolique abrupte, incisure basse (Fig. 6.6A)
    "Septic shock": dict(hrmean=115, sys=90, dia=45, notch=0.1, tau=1.0,
                         zc=0.02, peakfrac=0.22, ppv=8),
    "Cardiac tamponade": dict(hrmean=115, sys=100, dia=70, notch=0.3, tau=1.8, ppv=35),
    # défaillance VG : +dP/dt diminuée, pic arrondi, pression différentielle faible (Fig. 6.6B)
    "LV failure": dict(hrmean=90, sys=100, dia=75, notch=0.4, tau=2.0,
                       lvet=0.28, peakfrac=0.22),
    # obstacle sur l'éjection : montée lente (pulsus tardus)
    "Aortic stenosis": dict(hrmean=70, sys=105, dia=80, peakfrac=0.35, notch=0.15, lvet=0.38),
    "Aortic regurgitation": dict(hrmean=80, sys=160, dia=45, peakfrac=0.15, notch=0.1,
                                 tau=1.5, regurg=0.6),
    # artères rigides : PAs haute, PAd basse, pas de tamponnement (Fig. 6.7A)
    "Stiff arteries (elderly)": dict(hrmean=70, sys=165, dia=70, notch=0.2, tau=1.5, zc=0.12),
    "Bradycardia": dict(hrmean=45, sys=125, dia=70, lvet=0.36),
    "Tachycardia": dict(hrmean=150, sys=125, dia=75, lvet=0.28),
    "Underdamped line": dict(damping=0.12, fn=8),
    "Overdamped line": dict(damping=1.5, fn=8),
}


def get_preset(name):
    '''Paramètres complets d'un preset : défauts + modifications propres au preset'''
    if name not in PRESETS:
        raise ValueError(f"preset inconnu : {name!r}. Choix : {list(PRESETS)}")
    return {**ABP_DEFAULTS, **PRESETS[name]}


def abpsyn(sfabp=250,
           N=10,
           anoise=0,
           hrmean=None,
           hrstd=None,
           lfhfratio=None,
           sfint=1000,
           sys=None,
           dia=None,
           lvet=None,
           peakfrac=None,
           notch=None,
           tau=None,
           zc=None,
           regurg=None,
           ppv=None,
           fresp=0.2,
           damping=None,
           fn=None,
           seed=None,
           preset="Normal"):
    '''
    Comme ecgsyn, tous les paramètres ont une valeur par défaut. Ordre de priorité :
        argument explicite  >  preset  >  ABP_DEFAULTS
    ex. abpsyn(N=8, preset="Septic shock")
        abpsyn(N=8, preset="Septic shock", sys=100)   # surcharge d'un seul paramètre
    '''
    cfg = get_preset(preset)
    explicit = dict(hrmean=hrmean, hrstd=hrstd, lfhfratio=lfhfratio, sys=sys, dia=dia,
                    lvet=lvet, peakfrac=peakfrac, notch=notch, tau=tau, zc=zc,
                    regurg=regurg, ppv=ppv, damping=damping, fn=fn)
    cfg.update({k: v for k, v in explicit.items() if v is not None})
    hrmean, hrstd, lfhfratio = cfg["hrmean"], cfg["hrstd"], cfg["lfhfratio"]
    sys, dia = cfg["sys"], cfg["dia"]
    lvet, peakfrac, notch, tau, zc = cfg["lvet"], cfg["peakfrac"], cfg["notch"], cfg["tau"], cfg["zc"]
    regurg, ppv, damping, fn = cfg["regurg"], cfg["ppv"], cfg["damping"], cfg["fn"]

    # vérifier que sfint est un multiple entier de sfabp (comme dans ecgsyn)
    q = int(round(sfint / sfabp))
    if q * sfabp != sfint:
        print('sfint must be integer multiple of sfabp')
        return

    rng = np.random.default_rng(seed)    # générateur local : pas d'effet de bord global
    N = int(N)
    dia = min(dia, sys - 5)     # la diastolique doit rester sous la systolique

    # ---------- 1. Durée de chaque battement ----------
    T = beat_durations(N, hrmean, hrstd, lfhfratio, rng)
    starts = np.concatenate(([0.0], np.cumsum(T)[:-1]))
    Ts = np.minimum(lvet * np.sqrt(T), 0.6 * T)       # durée de la systole

    # Imprécision biologique (anoise, en mmHg) : le cœur n'est jamais parfaitement régulier.
    # Chaque battement a un volume d'éjection et une durée d'éjection légèrement différents.
    sv_jit = 1 + 0.010 * anoise * rng.standard_normal(N)
    Ts = np.minimum(Ts * (1 + 0.006 * anoise * rng.standard_normal(N)), 0.6 * T)

    # ---------- 2. Débit éjecté par le ventricule Q(t) ----------
    dt = 1 / sfint
    n = int(np.floor(np.sum(T) * sfint))
    t = np.arange(n) * dt
    Q = np.zeros(n)

    # Débit d'éjection en « beta » x^A (1-x)^B : pic en x = peakfrac, départ et fin
    # à pente nulle (le ventricule accélère le sang progressivement, il ne « claque » pas).
    pf = float(np.clip(peakfrac, 0.05, 0.95))
    A, B = pf * EJECTION_SHARPNESS, (1 - pf) * EJECTION_SHARPNESS
    q_norm = pf ** A * (1 - pf) ** B

    for k in range(N):
        beat = (t >= starts[k]) & (t < starts[k] + T[k])
        tb = t[beat] - starts[k]
        # volume d'éjection modulé par la respiration (origine de la PPV)
        sv = 1 + (ppv / 200) * np.sin(2 * np.pi * fresp * starts[k])

        qk = np.zeros(len(tb))
        ej = tb < Ts[k]
        x = tb[ej] / Ts[k]
        qk[ej] = x ** A * (1 - x) ** B / q_norm                            # éjection
        qk -= notch * 0.5 * np.exp(-0.5 * ((tb - Ts[k] - 0.015) / 0.012) ** 2)  # reflux bref -> incisure
        di = tb >= Ts[k]
        qk[di] -= regurg * 0.4 * np.exp(-(tb[di] - Ts[k]) / 0.25)          # fuite aortique
        Q[beat] = sv * sv_jit[k] * qk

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

    # Dérives physiologiques lentes (avant le capteur, comme le vrai signal) :
    #  - ondulation de la pression moyenne (tonus vasomoteur, respiration), < 0,25 Hz
    #  - micro-irrégularités lisses de la courbe, < 4 Hz (le capteur les filtre de toute façon)
    if anoise > 0:
        P = P + 0.5 * anoise * smooth_noise(rng, n, sfint, 0.25) \
              + 0.12 * anoise * smooth_noise(rng, n, sfint, 4.0, burn_s=1.0)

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

    return (p, imarks)


MARK_COLORS = ["#2878B5", "#D62728", "#2CA02C", "#9467BD"]
MARK_LABELS = ["Diastolic (foot)", "Systolic peak", "Dicrotic notch", "Dicrotic wave"]


def monitor_readings(t, p, imarks, window):
    '''
    Comme un moniteur : SYS/DIA (PAM), fréquence cardiaque, PPV et dP/dt max,
    calculés uniquement sur la partie visible de la courbe.
    Unités : mmHg, battements/min, % et mmHg/s.
    PAM = (PAs + 2 PAd) / 3, formule du chapitre 6.3.3 (PAC6).
    dP/dt max : pente ascensionnelle, normale ~1000 mmHg/s ;
    < 850 = fraction d'éjection abaissée, < 440 = mortalité accrue.
    '''
    feet = np.where((imarks == 0) & (t <= window))[0]
    peaks = np.where((imarks == 1) & (t <= window))[0]
    if len(feet) < 2 or len(peaks) < 1:
        return "ART   ---/---\n      (---)\nHR     -- /min\nPPV    -- %\ndP/dt  ---"

    sys_v = np.mean(p[peaks])
    dia_v = np.mean(p[feet])
    pam = (sys_v + 2 * dia_v) / 3
    hr = 60 / np.mean(np.diff(t[feet]))

    # pression pulsée de chaque battement : pic - pied qui le précède
    pp = []
    for pk in peaks:
        before = feet[feet < pk]
        if len(before) > 0:
            pp.append(p[pk] - p[before[-1]])
    if len(pp) >= 2:
        pp = np.array(pp)
        ppv = 100 * (pp.max() - pp.min()) / ((pp.max() + pp.min()) / 2)
        ppv_txt = f"{ppv:4.0f}"
    else:
        ppv_txt = "  --"

    # dP/dt max sur la montée systolique (pied -> pic) de chaque battement visible
    slopes = []
    for pk in peaks:
        before = feet[feet < pk]
        if len(before) > 0 and pk - before[-1] >= 2:
            seg = slice(before[-1], pk + 1)
            slopes.append(np.max(np.diff(p[seg]) / np.diff(t[seg])))
    dpdt_txt = f"{np.mean(slopes):5.0f}" if slopes else "  ---"

    return (f"ART  {sys_v:3.0f}/{dia_v:<3.0f}\n"
            f"      ({pam:3.0f})\n"
            f"HR   {hr:4.0f} /min\n"
            f"PPV  {ppv_txt} %\n"
            f"dP/dt{dpdt_txt}")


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


def interactive_abp():

    from matplotlib.widgets import Slider, Button, RadioButtons

    # ----------------------------------
    # Initial parameters (preset « Normal »)
    # ----------------------------------

    params = {
        "time_to_draw": 8,
        "sfabp": 250,
        "rr_resp": 12,
        "anoise": 0.0,
        "seed": 0,
        **get_preset("Normal"),
    }
    PRESET_KEYS = list(ABP_DEFAULTS.keys())     # curseurs modifiés par un preset

    def generate():
        p, marks = abpsyn(
            sfabp=params["sfabp"],
            N=calc_N(params["hrmean"], params["time_to_draw"]),
            anoise=params["anoise"],
            fresp=params["rr_resp"] / 60,
            seed=int(params["seed"]),
            **{k: params[k] for k in PRESET_KEYS},
        )
        t = np.arange(len(p)) / params["sfabp"]
        return t, p, marks

    t, p, marks = generate()

    # ----------------------------------
    # Figure
    # ----------------------------------

    fig, ax = plt.subplots(figsize=(15, 9.5))
    plt.subplots_adjust(left=0.08, bottom=0.55, right=0.78, top=0.92)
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
        0.81, 0.76, "", fontsize=15, family="monospace",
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

    left_col = [
        ("time_to_draw", "Window (s)", 2, 30),
        ("hrmean", "Heart rate (BPM)", 30, 180),
        ("hrstd", "HR std (BPM)", 0, 10),
        ("lfhfratio", "LF/HF ratio", 0.1, 3),
        ("sys", "Systolic (mmHg)", 60, 220),
        ("dia", "Diastolic (mmHg)", 20, 130),
        ("ppv", "Resp. PPV (%)", 0, 40),
        ("rr_resp", "Resp. rate (/min)", 6, 40),
    ]
    right_col = [
        ("lvet", "LV ejection time (s)", 0.15, 0.5),
        ("peakfrac", "Upstroke delay", 0.1, 0.8),
        ("notch", "Dicrotic notch depth", 0, 1.5),
        ("tau", "Diastolic decay RC (s)", 0.3, 4),
        ("zc", "Aortic impedance Zc", 0, 0.3),
        ("regurg", "Aortic regurgitation", 0, 1),
        ("damping", "Line damping ζ", 0.05, 2),
        ("fn", "Line natural freq (Hz)", 4, 40),
        ("anoise", "Biological variability", 0, 5),
    ]

    step = 0.041
    for row, (name, label, lo, hi) in enumerate(left_col):
        create_slider(name, label, [0.15, 0.45 - row * step, 0.24, 0.024], lo, hi)
    for row, (name, label, lo, hi) in enumerate(right_col):
        create_slider(name, label, [0.57, 0.45 - row * step, 0.19, 0.024], lo, hi)

    # ----------------------------------
    # Update
    # ----------------------------------

    state = {"busy": False}   # suspend le rafraîchissement pendant un réglage groupé des curseurs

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
            visible = p[t <= params["time_to_draw"]]
            ax.set_ylim(max(0, visible.min() - 15), visible.max() + 25)
            monitor.set_text(monitor_readings(t, p, marks,
                                              params["time_to_draw"]))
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

    fig.text(0.81, 0.69, "Clinical presets", fontsize=11, fontweight="bold")
    radio_ax = fig.add_axes([0.81, 0.17, 0.18, 0.51])
    radio = RadioButtons(radio_ax, list(PRESETS.keys()))
    for lbl in radio.labels:
        lbl.set_fontsize(9)
    # un preset remet à zéro tous les paramètres physiologiques (défauts + son écart)
    radio.on_clicked(lambda label: set_many(get_preset(label)))

    # ----------------------------------
    # Buttons
    # ----------------------------------

    reset_button = Button(fig.add_axes([0.81, 0.04, 0.07, 0.05]), "Reset")

    def reset(event):
        state["busy"] = True
        for s in sliders.values():
            s.reset()
        state["busy"] = False
        radio.set_active(0)          # revient sur « Normal » (redessine via set_many)

    reset_button.on_clicked(reset)

    new_button = Button(fig.add_axes([0.89, 0.04, 0.09, 0.05]), "New beats")

    def new_beats(event):
        params["seed"] += 1
        redraw()

    new_button.on_clicked(new_beats)

    redraw()
    plt.show()


if __name__ == "__main__":
    interactive_abp()
