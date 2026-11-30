import json
import math
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import ifft
import scipy.integrate as integrate


J = 1j

'''
ecgsyn implementation
function [s, ipeaks] = ecgsyn(sfecg,N,Anoise,hrmean,hrstd,lfhfratio,sfint,ti,ai,bi)
sfecg: sampling freq ecg
N: heart beat number
anoise: additive noise
hrmean
hrstd
lfhfratio: LF/HF ratio
sfint: internal sampling frequency
ti: angles of extremea [-70 -15 0 15 100] degrees
ai = z-position of extrema [1.2 -5 30 -7.5 0.75]
bi = Gaussian width of peaks [0.25 0.1 0.1 0.1 0.4]

====================================================================
Original copyrights:

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

ecgsyn.m and its dependents are freely availble from Physionet - 
http://www.physionet.org/ - please report any bugs to the authors above.
====================================================================
'''
def ecgsyn(sfecg=256,
           N=256,
           anoise=0,
           hrmean=60,
           hrstd=1,
           lfhfratio=0.6,
           sfint=512,
           ti=[-70, -15, 0, 15, 100],
           ai=[1.2, -5, 30, -7.5, 0.75], # PQRST
           bi=[0.25, 0.1, 0.1, 0.1, 0.4] # PQRST
           ):

    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks
    
    # adjust extrema parameters for mean heart rate
    hrfact = math.sqrt(hrmean / 60)
    hrfact2 = math.sqrt(hrfact)
    bi = [b*hrfact for b in bi]

    ti = [tii*np.pi/180 for tii in ti]
    ti = [hrfact2*ti[0], hrfact*ti[1], ti[2], hrfact*ti[3], hrfact2*ti[4]]

    # check that sfint is an integer multiple of sfecg
    q = np.round(sfint/sfecg)
    qd = sfint//sfecg
    if not q == qd:
        print('sfint must be integer multiple of sfecg')
        return

    # define frequency parameters for rr process
    # flo and fhi correspond to the Mayer waves and ressp.PIratory rate respectively
    flo = 0.1
    fhi = 0.25
    flostd = 0.01
    fhistd = 0.01

    # calculate time scales for rr and total output
    sampfreqrr = 1
    trr = 1 / sampfreqrr
    tstep = 1 / sfecg
    rrmean = (60 / hrmean)
    Nrr = 2 ** (math.ceil(np.log2(N * rrmean / trr)))

    # compute rr process
    rr0 = rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sampfreqrr, Nrr)

    # upsample rr time series from 1 Hz to sfint Hz
    idx = np.arange(0.0, len(rr0), 1.0)
    idx_interp = np.arange(0.0, len(rr0), 1/sfint)
    rr = np.interp(idx_interp, idx, rr0)

    # make the rr n time series
    dt = 1 / sfint
    rrn = np.zeros(len(rr))
    tecg = 0

    i = 0
    while i < len(rr):
        tecg += rr[i]
        ip = int(np.round(tecg / dt))-1
        for ii in np.arange(i, ip):
            if ii >= len(rr):
                break
            rrn[ii] = rr[i]
        i = ip
    Nt = len(rr)-1

    x0 = [1, 0, 0.04]
    Tspan = np.arange(0, (Nt)*dt, dt)

    '''ode with dop853'''
    # solver = integrate.ode(desrivecgsyn)
    # solver.set_integrator('dop853')
    # solver.set_f_params([], rrn, sfint, ti, ai, bi)
    # t0 = 0.0
    # solver.set_initial_value(x0, t0)
    # X0 = np.empty((len(Tspan), 3))
    # X0[0] = x0
    # k = 1
    # while solver.successful() and solver.t < (Nt-1)*dt:
    #     solver.integrate(Tspan[k])
    #     X0[k] = solver.y
    #     k += 1

    X0 = integrate.odeint(desrivecgsyn, x0, Tspan, args=([], rrn, sfint, ti, ai, bi))

    # downsample to required sfecg
    X = X0[::int(q)]

    # extract R - peaks times

    ipeaks = detectpeaks(X, ti, sfecg)

    # Scale signal to line between - 0.4 and 1.2 mV
    z = [xx[2] for xx in X]
    zmin = np.min(z)
    zmax = np.max(z)
    zrange = zmax - zmin
    z = (z - zmin) * (1.6) / zrange - 0.4

    # include additive uniformly distributed measurement noise
    eta = 2 * np.random.rand(len(z)) - 1
    s = z + anoise * eta

    return (s, ipeaks)

def rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sfrr, n):
    w1 = 2*np.pi*flo
    w2 = 2*np.pi*fhi
    c1 = 2*np.pi*flostd
    c2 = 2*np.pi*fhistd
    sig2 = 1
    sig1 = lfhfratio
    rrmean = 60/hrmean
    rrstd = 60*hrstd/(hrmean*hrmean)

    df = sfrr/n
    w = np.arange(0, n)*2*np.pi*df
    dw1 = w-w1
    dw2 = w-w2

    Hw1 = sig1*np.exp(-0.5*(dw1/c1)**2)/np.sqrt(2*np.pi*c1**2)
    Hw2 = sig2*np.exp(-0.5*(dw2/c2)**2)/np.sqrt(2*np.pi*c2**2)
    Hw = Hw1 + Hw2
    Hw0 = []
    for h in Hw[0:n//2]:
        Hw0.append(h)
    for h in Hw[n//2-1::-1]:
        Hw0.append(h)
    Sw = [sfrr/2*np.sqrt(h) for h in Hw0]

    ph0 = 2*np.pi*np.random.rand(n//2-1)
    ph = []
    ph.append(0)
    for v in ph0:
        ph.append(v)
    ph.append(0)
    for v in ph0[::-1]:
        ph.append(-v)
    SwC = [Sw[m]*np.exp(J*ph[m]) for m in range(len(Sw))]
    x = (1/n)*np.real(ifft(SwC))

    xstd = np.std(x)

    ratio = rrstd/xstd

    rr = rrmean + x*ratio

    return rr


def detectpeaks(X, thetap, sfecg):
    N = len(X)
    irpeaks = np.zeros(N)

    theta = [np.arctan2(X[m][1], X[m][0]) for m in range(len(X))]
    ind0 = -1*np.ones(N)
    for i in range(N-1):
        j = [v for v in filter(lambda x:theta[i]<= thetap[x] and thetap[x] <= theta[i+1], range(len(thetap)))]
        if len(j) > 0:
            d1 = thetap[j[0]] - theta[i]
            d2 = theta[i + 1] - thetap[j[0]]

            if d1 < d2:
                ind0[i] = j[0]
            else:
                ind0[i+1] = j[0]

    d = np.ceil(sfecg / 64)
    d = np.max([2, d])
    ind = -1*np.ones(N)
    z = [xx[2] for xx in X]
    zmin = np.min(z)
    zmax = np.max(z)
    zext = [zmin, zmax, zmin, zmax, zmin]
    sext = [1, -1, 1, -1, 1]
    for i in range(5):
        # clear ind1 Z k vmax imax iext
        ind1 = [v for v in filter(lambda a: ind0[a]==i, range(len(ind0)))]

        if len(ind1) == 0:
            continue
        n = len(ind1)

        Z = np.ones(shape=(n, int(2 * d + 1))) * zext[i] * sext[i]
        for j in np.arange(-d,d+1,1):
            k = [v for v in filter(lambda a: 0<= ind1[a]+j and ind1[a]+j <= N-1, range(len(ind1)))]
            for kk in k:
                Z[kk][int(d + j)] = z[int(ind1[kk] + j-1)] * sext[i]

        vmax = np.max(Z, axis=1)
        ivmax = np.argmax(Z, axis=1)
        iext = np.add(ivmax,ind1)
        iext = np.add(iext, -d-2)
        for ii in iext:
            ind[int(ii)] = i

    return ind


def desrivecgsyn(y0, t, flag, rr, sfint, ti, ai, bi):
# def desrivecgsyn(t, y0, flag, rr, sfint, ti, ai, bi):
    # function dxdt = derivsecgsyn(t, x, flag, rr, sfint, ti, ai, bi)
    # dxdt = derivsecgsyn(t, x, flag, rr, sampfreq, ti, ai, bi)
    # ODE file for generating the synthetic ECG
    # This file provides dxdt = F(t, x) taking input paramters:
    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks

    # Copyright(c) 2003 by Patrick McSharry & Gari Clifford, All Rights Reserved
    # See IEEE Transactions On Biomedical Engineering, 50(3), 289 - 294, March 2003.
    # Contact P.McSharry(patrick AT mcsharry DOT net) or % G.D.Clifford(gari AT mit DOT edu)

    xi = np.cos(ti)
    yi = np.sin(ti)
    ta = np.arctan2(y0[1], y0[0])
    r0 = 1
    a0 = 1.0 - np.sqrt(y0[0] ** 2 + y0[1]**2 ) / r0
    ip = int(np.floor(t * sfint))
    ip = np.clip(ip, 0, len(rr)-1)
    w0 = 2 * np.pi / rr[ip]

    w0 = 2 * np.pi / rr[ip]

    fresp = 0.25
    zbase = 0.005 * np.sin(2 * np.pi * fresp * t)

    dx1dt = a0 * y0[0] - w0 * y0[1]
    dx2dt = a0 * y0[1] + w0 * y0[0]

    # dti = np.remainder(ta - ti, 2 * np.pi)
    dti = [ta-tii for tii in ti]
    for m in range(len(dti)):
        if dti[m] >= 0:
            dti[m] = np.remainder(dti[m], 2*np.pi)
        else:
            dti[m] = -np.remainder(-dti[m],2*np.pi)

    dx3dt = -np.sum([ai[m]*dti[m]*np.exp(-0.5*(dti[m]/bi[m])**2) for m in range(len(ai))]) - 1.0*(y0[2]-zbase)

    return [dx1dt, dx2dt, dx3dt]

def main():
    sfecg=256
    N=3
    anoise=0
    hrmean=60
    hrstd=1
    lfhfratio=0.6
    sfint=512
    ti=[-70, -15, 0, 15, 100]
    ai=[1.2, -5, 30, -7.5, 0.75] # PQRST
    bi=[0.25, 0.1, 0.1, 0.1, 0.4] # PQRST

    s, peaks = ecgsyn(sfecg, N, anoise, hrmean, hrstd, lfhfratio, sfint, ti, ai, bi)

    # Time axis in seconds
    time = np.arange(len(s)) / sfecg

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 5))

    # ECG waveform
    ax.plot(
        time,
        s,
        color='#B22222',
        linewidth=1.4,
        label='ECG signal'
    )

    # ECG paper-like grid
    ax.set_xticks(np.arange(0, time[-1], 0.2))
    ax.set_xticks(np.arange(0, time[-1], 0.04), minor=True)

    ax.set_yticks(np.arange(-0.4, 1.21, 0.2))
    ax.set_yticks(np.arange(-0.4, 1.21, 0.04), minor=True)

    ax.grid(which='major', color='#E6A0A0', linewidth=0.4)
    ax.grid(which='minor', color='#F5DADA', linewidth=0.2)

    # Identify PQRST peaks
    peak_colors = {
        0: '#2878B5',  # P
        1: '#E69F00',  # Q
        2: '#D62728',  # R
        3: '#2CA02C',  # S
        4: '#9467BD'   # T
    }

    peak_labels = {
        0: 'P',
        1: 'Q',
        2: 'R',
        3: 'S',
        4: 'T'
    }

    for peak_type in range(5):

        indices = np.where(peaks == peak_type)[0]

        ax.scatter(
            time[indices],
            s[indices],
            color=peak_colors[peak_type],
            s=25,
            zorder=5,
            label=peak_labels[peak_type]
        )

    # Labels and title
    ax.set_title(
        'Synthetic Electrocardiogram (ECG)',
        fontsize=17,
        fontweight='bold',
        pad=15
    )

    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Normalized ECG amplitude', fontsize=12)

    # Axis limits
    ax.set_xlim(0, time[-1])
    ax.set_ylim(-1.5, 2.5)


    # Styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig(
    "synthetic_ECG.png",
    dpi=300,
    bbox_inches="tight"
    )


def calc_N(hrmean,time_to_draw):
    return max(np.ceil(hrmean/60*time_to_draw),3)


PEAK_COLORS = ["#2878B5", "#E69F00", "#D62728", "#2CA02C", "#9467BD"]
PEAK_LABELS = ["P", "Q", "R", "S", "T"]


# ======================================================================
# API : fonctions utilisables sans interface graphique
# (appelées par l'interface matplotlib ci-dessous ET par le back-end FastAPI)
# ======================================================================

# Paramètres par défaut d'une simulation
# (wave_P ... wave_T = amplitudes ai des ondes P, Q, R, S, T)
DEFAULT_PARAMS = {
    "time_to_draw": 2,
    "anoise": 0.0,
    "hrmean": 100,
    "hrstd": 1.0,
    "lfhfratio": 0.6,
    "sfecg": 256,
    "sfint": 512,
    "wave_P": 1.2,
    "wave_Q": -5,
    "wave_R": 30,
    "wave_S": -7.5,
    "wave_T": 0.75,
    "seed": 0,
}

# Paramètres réglables : libellé et bornes (utilisés pour les curseurs,
# côté matplotlib comme côté Vue)
PARAM_SPECS = {
    "time_to_draw": {"label": "Window of time (s)", "min": 0.1, "max": 10},
    "hrmean": {"label": "Heart rate (BPM)", "min": 40, "max": 180},
    "hrstd": {"label": "HR standard deviation", "min": 0, "max": 10},
    "lfhfratio": {"label": "LF/HF ratio", "min": 0.1, "max": 3},
    "anoise": {"label": "Noise amplitude", "min": 0, "max": 0.5},
    "wave_P": {"label": "P amplitude", "min": -20, "max": 30},
    "wave_Q": {"label": "Q amplitude", "min": -20, "max": 30},
    "wave_R": {"label": "R amplitude", "min": -20, "max": 50},
    "wave_S": {"label": "S amplitude", "min": -20, "max": 30},
    "wave_T": {"label": "T amplitude", "min": -20, "max": 30},
}

INT_PARAMS = {"sfecg", "sfint", "seed"}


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
    if p["sfecg"] <= 0 or p["sfint"] <= 0 or p["sfint"] % p["sfecg"] != 0:
        raise ValueError("sfint doit être un multiple entier de sfecg")
    return p


def generate_ecg(params=None):
    '''
    Fonction principale : paramètres -> données de l'ECG.

    params : dictionnaire (partiel ou complet) de paramètres, voir DEFAULT_PARAMS.
    Renvoie un dictionnaire directement sérialisable en JSON :
        signal      : "ecg"
        params      : paramètres complets utilisés
        readings    : valeurs lues comme sur un moniteur (hr)
        t           : temps (s)
        ecg         : amplitude de l'ECG (normalisée)
        peaks       : marqueur de chaque échantillon (-1, 0..4 = P, Q, R, S, T)
        peak_labels : nom des marqueurs 0..4
    '''
    p = check_params(params)
    # graine fixe : mêmes paramètres -> même courbe (utile pour l'export)
    np.random.seed(p["seed"])
    s, peaks = ecgsyn(
        sfecg=p["sfecg"],
        N=calc_N(p["hrmean"], p["time_to_draw"]),
        anoise=p["anoise"],
        hrmean=p["hrmean"],
        hrstd=p["hrstd"],
        lfhfratio=p["lfhfratio"],
        sfint=p["sfint"],
        ai=[p[f"wave_{w}"] for w in PEAK_LABELS],
    )
    s = np.asarray(s)
    peaks = np.asarray(peaks).astype(int)
    t = np.arange(len(s)) / p["sfecg"]

    # On ne garde que la fenêtre demandée
    keep = t <= p["time_to_draw"]
    t, s, peaks = t[keep], s[keep], peaks[keep]

    # Fréquence cardiaque mesurée à partir des pics R
    r = np.where(peaks == 2)[0]
    hr = float(60 / np.mean(np.diff(t[r]))) if len(r) >= 2 else None

    return {
        "signal": "ecg",
        "params": p,
        "readings": {"hr": hr},
        "t": np.round(t, 4).tolist(),
        "ecg": np.round(s, 4).tolist(),
        "peaks": peaks.tolist(),
        "peak_labels": PEAK_LABELS,
    }


def export_ecg(data, fmt="csv"):
    '''
    Convertit les données renvoyées par generate_ecg() en texte exportable.
    fmt = "csv"  : une ligne par échantillon (time_s, ecg, peak)
    fmt = "json" : paramètres + mesures + échantillons
    '''
    if fmt == "csv":
        lines = ["time_s,ecg,peak"]
        for t, v, pk in zip(data["t"], data["ecg"], data["peaks"]):
            label = data["peak_labels"][pk] if pk >= 0 else ""
            lines.append(f"{t},{v},{label}")
        return "\n".join(lines) + "\n"
    if fmt == "json":
        content = dict(data)
        content["exported_at"] = datetime.now().isoformat(timespec="seconds")
        return json.dumps(content, indent=2, ensure_ascii=False)
    raise ValueError(f"Format inconnu : {fmt} (csv ou json)")


def save_ecg(data, folder="exports", formats=("csv", "json")):
    '''Enregistre les données dans des fichiers horodatés ; renvoie les chemins créés'''
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = []
    for fmt in formats:
        path = os.path.join(folder, f"ecg_{stamp}.{fmt}")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(export_ecg(data, fmt))
        paths.append(path)
    return paths


# ======================================================================
# Interface interactive matplotlib
# ======================================================================

def interactive_ecg():

    from matplotlib.widgets import Slider, Button

    # ----------------------------------
    # Initial parameters
    # ----------------------------------

    params = dict(DEFAULT_PARAMS)
    state = {"data": None}    # dernières données générées (pour l'export)

    # ----------------------------------
    # Generate initial ECG
    # ----------------------------------

    def generate():
        data = generate_ecg(params)
        state["data"] = data
        return (np.asarray(data["t"]), np.asarray(data["ecg"]),
                np.asarray(data["peaks"]))

    t, s, peaks = generate()

    # ----------------------------------
    # Figure
    # ----------------------------------

    fig, ax = plt.subplots(figsize=(15, 7))

    plt.subplots_adjust(
        left=0.12,
        bottom=0.48,
        right=0.95,
        top=0.88
    )

    fig.suptitle(
        "Interactive ECGSYN Simulator",
        fontsize=18,
        fontweight="bold"
    )

    # ----------------------------------
    # ECG plot
    # ----------------------------------

    line, = ax.plot(
        t,
        s,
        color="#B22222",
        linewidth=1.2
    )

    ax.set_title("Synthetic ECG")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (normalized)")

    ax.grid(which="major", color="#E6A0A0")
    ax.grid(which="minor", color="#F5DADA")

    ax.minorticks_on()

    ax.set_xlim(0, params["time_to_draw"])

    ax.set_ylim(
        min(-1, np.min(s) - 0.2),
        max(2, np.max(s) + 0.2)
    )

    # ----------------------------------
    # Peak markers
    # ----------------------------------

    markers = []

    for i in range(5):

        indices = np.where(peaks == i)[0]

        marker = ax.scatter(
            t[indices],
            s[indices],
            color=PEAK_COLORS[i],
            s=25,
            label=PEAK_LABELS[i]
        )

        markers.append(marker)

    ax.legend(loc="upper right", ncol=5)

    # ----------------------------------
    # Slider creation helper
    # ----------------------------------

    sliders = {}

    def create_slider(name, position):

        spec = PARAM_SPECS[name]
        slider_ax = fig.add_axes(position)

        slider = Slider(
            slider_ax,
            spec["label"],
            spec["min"],
            spec["max"],
            valinit=params[name]
        )

        sliders[name] = slider

    # ----------------------------------
    # Physiological parameter sliders
    # ----------------------------------

    for row, name in enumerate(["time_to_draw", "hrmean", "hrstd",
                                "lfhfratio", "anoise"]):
        create_slider(name, [0.15, 0.39 - row * 0.05, 0.7, 0.025])

    # ----------------------------------
    # PQRST amplitude sliders
    # ----------------------------------

    for i, wave in enumerate(PEAK_LABELS):

        y = 0.12 - i * 0.035

        create_slider(f"wave_{wave}", [0.15, y, 0.7, 0.02])

    # ----------------------------------
    # Update function
    # ----------------------------------

    def redraw():

        try:

            t, s, peaks = generate()

            line.set_data(t, s)

            # Update peak markers
            for i in range(5):

                indices = np.where(peaks == i)[0]

                markers[i].set_offsets(
                    np.column_stack((t[indices], s[indices]))
                    if len(indices) > 0
                    else np.empty((0, 2))
                )

            ax.set_xlim(0, params["time_to_draw"])

            ax.set_ylim(
                min(-1, np.min(s) - 0.2),
                max(2, np.max(s) + 0.2)
            )

            fig.canvas.draw_idle()

        except Exception as e:

            print("ECG generation error:", e)

    def update(value):

        for name in sliders:

            params[name] = sliders[name].val

        redraw()

    # ----------------------------------
    # Connect sliders
    # ----------------------------------

    for slider in sliders.values():

        slider.on_changed(update)

    # ----------------------------------
    # Reset button
    # ----------------------------------

    reset_ax = fig.add_axes([0.92, 0.05, 0.05, 0.05])

    reset_button = Button(
        reset_ax,
        "Reset"
    )

    def reset(event):

        for slider in sliders.values():

            slider.reset()

    reset_button.on_clicked(reset)

    # ----------------------------------
    # New beats button (nouvelle graine aléatoire)
    # ----------------------------------

    new_button = Button(fig.add_axes([0.89, 0.12, 0.08, 0.05]), "New beats")

    def new_beats(event):
        params["seed"] += 1
        redraw()

    new_button.on_clicked(new_beats)

    # ----------------------------------
    # Export button
    # ----------------------------------

    export_button = Button(fig.add_axes([0.89, 0.19, 0.08, 0.05]), "Export data")
    export_msg = fig.text(0.01, 0.925, "", fontsize=9, color="#2CA02C")

    def export(event):
        try:
            paths = save_ecg(state["data"])
            export_msg.set_color("#2CA02C")
            base = os.path.splitext(paths[0])[0]
            export_msg.set_text(f"Exported: {base} (.csv, .json)")
        except Exception as e:
            export_msg.set_color("#D62728")
            export_msg.set_text(f"Export error: {e}")
        fig.canvas.draw_idle()

    export_button.on_clicked(export)

    # ----------------------------------
    # Afficher / cacher les points de contrôle des courbes
    # ----------------------------------

    points_button = Button(fig.add_axes([0.89, 0.26, 0.08, 0.05]), "Hide points")

    def toggle_points(event):
        visible = not markers[0].get_visible()
        for m in markers:
            m.set_visible(visible)
        ax.get_legend().set_visible(visible)   # la légende ne décrit que les points
        points_button.label.set_text("Hide points" if visible else "Show points")
        fig.canvas.draw_idle()

    points_button.on_clicked(toggle_points)

    plt.show()


if __name__ == "__main__":
    interactive_ecg()
