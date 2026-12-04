# Simulateurs de signaux physiologiques : export des données et intégration

🇫🇷 Français | 🇬🇧 [English](SIMULATORS.en.md)

Ce dossier contient quatre simulateurs de signaux physiologiques synthétiques.
Chacun peut être utilisé de deux façons :

1. **en local**, via une fenêtre interactive matplotlib (curseurs, presets, boutons) ;
2. **dans l'application web** (FastAPI + Vue), via des fonctions Python et une API REST.

| Fichier | Signal | Nom dans l'API |
|---|---|---|
| `capnography.py` | Capnogramme (CO2 expiré) | `capno` |
| `pression_arterielle.py` | Pression artérielle invasive (ABP) | `abp` |
| `spo2.py` | Oxymétrie de pouls (pléthysmogramme + SpO2) | `spo2` |
| `ecg.py` | Électrocardiogramme (ECGSYN) | `ecg` |
| `api.py` | Routes FastAPI pour les quatre signaux | — |

---

## 1. Prérequis

- Python **3.10 ou plus**
- Dépendances :

```
numpy
scipy
matplotlib
fastapi
uvicorn
```

> Les quatre fichiers importent `matplotlib` au chargement : il doit donc aussi être installé côté back-end.

---

## 2. Utilisation en local (fenêtre matplotlib)

```bash
py capnography.py           # ou pression_arterielle.py, spo2.py, ecg.py
```

Boutons disponibles dans chaque fenêtre :

| Bouton | Rôle |
|---|---|
| **Export data** | Exporte la courbe affichée en CSV **et** en JSON |
| **Hide points / Show points** | Cache ou affiche les points de contrôle de la courbe (et leur légende) |
| **Reset** | Remet tous les curseurs à leur valeur initiale |
| **New beats / New breaths** | Génère une nouvelle courbe aléatoire avec les mêmes paramètres |
| *Clinical presets* | Applique des paramètres typiques d'une situation clinique (sauf ECG) |

### Le bouton « Export data »

Un clic crée deux fichiers horodatés dans le dossier `exports/`
(créé automatiquement **dans le dossier depuis lequel le script est lancé**) :

```
exports/capno_20261130_142530.csv
exports/capno_20261130_142530.json
```

Le chemin des fichiers créés s'affiche en vert dans la fenêtre. Les données exportées
correspondent exactement à ce qui est affiché (fenêtre de temps et paramètres courants).

---

## 3. Formats d'export

### CSV : une ligne par échantillon

La dernière colonne de marqueur contient le nom du point de contrôle, ou reste vide pour un point ordinaire.

| Signal | Colonnes |
|---|---|
| capno | `time_s, co2_mmHg, phase` |
| abp | `time_s, pressure_mmHg, mark` |
| spo2 | `time_s, pleth_pct_dc, mark, spo2_displayed_pct, sao2_true_pct, red, ir` |
| ecg | `time_s, ecg, peak` |

Exemple (`capno`) :

```csv
time_s,co2_mmHg,phase
1.58,0.443,
1.59,0.748,Phase II start
1.6,1.256,
```

### JSON : paramètres + mesures + échantillons

```json
{
  "signal": "capnography",
  "params":   { "time_to_draw": 20, "rrmean": 15, "etco2": 38, "seed": 0, "...": "..." },
  "readings": { "etco2": 37.6, "rr": 15.2 },
  "t":        [0.0, 0.01, 0.02, "..."],
  "co2":      [0.0, 0.0, 0.0, "..."],
  "phases":   [-1, -1, -1, "..."],
  "phase_labels": ["Phase II start", "Phase III start", "EtCO2", "Baseline"],
  "exported_at": "2026-11-30T14:25:30"
}
```

Champs propres à chaque signal :

| Signal | Courbe(s) | Marqueurs | `readings` |
|---|---|---|---|
| capno | `co2` | `phases` / `phase_labels` | `etco2`, `rr` |
| abp | `p` | `marks` / `mark_labels` | `sys`, `dia`, `map`, `hr`, `ppv` |
| spo2 | `pleth`, `spo2`, `sao2`, `red`, `ir` | `marks` / `mark_labels` | `spo2`, `pr`, `pi`, `sao2`, `alarm` |
| ecg | `ecg` | `peaks` / `peak_labels` (P, Q, R, S, T) | `hr` |

Les marqueurs valent `-1` pour un point ordinaire, sinon l'indice dans la liste des labels.
Une valeur non mesurable vaut `null` (ex. : `spo2` avant le premier battement).

---

## 4. Utilisation en Python (sans interface)

Chaque fichier expose les mêmes fonctions (exemple avec la capnographie) :

```python
from capnography import generate_capno, export_capno, save_capno

data = generate_capno({"rrmean": 20, "etco2": 45})   # paramètres partiels acceptés
print(data["readings"])                               # {'etco2': ..., 'rr': ...}

csv_text  = export_capno(data, "csv")                 # texte CSV
json_text = export_capno(data, "json")                # texte JSON
paths     = save_capno(data, folder="exports")        # écrit les 2 fichiers, renvoie leurs chemins
```

| Fonction / constante | Rôle |
|---|---|
| `generate_xxx(params)` | Paramètres → dictionnaire de données (sérialisable en JSON) |
| `export_xxx(data, fmt)` | Données → texte `"csv"` ou `"json"` |
| `save_xxx(data, folder)` | Écrit les fichiers CSV + JSON horodatés |
| `DEFAULT_PARAMS` | Valeurs par défaut de tous les paramètres |
| `PARAM_SPECS` | Libellé, minimum et maximum de chaque paramètre réglable |
| `PRESETS` | Situations cliniques prédéfinies (sauf ECG) |

`xxx` = `capno`, `abp`, `spo2` ou `ecg`.

**À savoir :**
- Un paramètre inconnu ou hors bornes lève une `ValueError`.
- Mêmes paramètres (y compris `seed`) → **même courbe**. Pour une nouvelle courbe aléatoire, changer `seed`.
- ABP : `sys` doit être supérieure à `dia`.

---

## 5. Intégration dans l'application (FastAPI)

### 5.1 Routes disponibles

Pour chaque signal `{signal}` ∈ `capno`, `abp`, `spo2`, `ecg` :

| Méthode | Route | Corps (JSON) | Réponse |
|---|---|---|---|
| GET | `/api/{signal}/config` | — | `defaults`, `specs`, `presets` (pour construire l'interface) |
| POST | `/api/{signal}/generate` | paramètres (optionnels) | données de la courbe (format JSON ci-dessus) |
| POST | `/api/{signal}/export?fmt=csv` | paramètres (optionnels) | fichier à télécharger (`fmt=csv` ou `fmt=json`) |

Erreurs : paramètre inconnu, hors bornes ou format invalide → **HTTP 400** avec un message dans `detail`.

### 5.2 Tester l'API seule

```bash
py -m uvicorn api:app --reload
```

Puis ouvrir <http://127.0.0.1:8000/docs> pour tester toutes les routes dans le navigateur.

### 5.3 Brancher dans le back-end du projet

1. Copier `capnography.py`, `pression_arterielle.py`, `spo2.py`, `ecg.py` et `api.py`
   dans le dossier du back-end (à côté de `main.py`).
2. Dans le `main.py` du projet (là où se trouve `app = FastAPI()`) :

```python
from fastapi import FastAPI
from api import router              # ← ajouter

app = FastAPI()
app.include_router(router)          # ← ajouter, après la création de app
```

3. Ajouter au `requirements.txt` : `numpy`, `scipy`, `matplotlib`.

> Si le back-end est un package (ex. `app/main.py`), adapter les imports :
> `from app.api import router`, et dans `api.py` `from app import capnography, ...`.

### 5.4 Côté front-end (Vue)

**Proxy en développement**: le serveur Vite (port 5173) et FastAPI (port 8000) n'ont pas
le même port. Dans `vite.config.js` :

```js
export default defineConfig({
  // ...
  server: { proxy: { "/api": "http://localhost:8000" } },
})
```

En production (Docker), le reverse proxy (nginx…) doit rediriger `/api` vers le back-end.

**Afficher une courbe** (exemple avec Plotly) :

```js
import axios from "axios"
import Plotly from "plotly.js-dist-min"

const { data } = await axios.post("/api/capno/generate", { rrmean: 20, etco2: 45 })
Plotly.newPlot("chart", [{ x: data.t, y: data.co2, mode: "lines" }])
```

**Construire les curseurs** à partir de la configuration :

```js
const { data: config } = await axios.get("/api/capno/config")
// config.specs   -> { rrmean: { label, min, max }, ... }  : un <input type="range"> par entrée
// config.defaults -> valeurs initiales
// config.presets  -> boutons "Clinical presets"
// À chaque changement de curseur : renvoyer les paramètres à /generate et redessiner.
```

**Bouton « Exporter »** (téléchargement du fichier) :

```js
async function exportData(params, fmt = "csv") {
  const res = await axios.post(`/api/capno/export?fmt=${fmt}`, params, { responseType: "blob" })
  const url = URL.createObjectURL(res.data)
  const a = document.createElement("a")
  a.href = url
  a.download = `capno.${fmt}`
  a.click()
  URL.revokeObjectURL(url)
}
```

Envoyer **les mêmes paramètres** (dont `seed`) que pour l'affichage : le fichier téléchargé
contiendra alors exactement la courbe affichée.

**Cacher les points de contrôle** : les marqueurs (`phases`, `marks`, `peaks`) sont dans les
données ; il suffit d'ajouter ou non une trace de points dans le graphique selon un booléen.

---

## 6. Limites connues

- `ecg.py` : le curseur « T amplitude » est placé hors de la fenêtre matplotlib (position y négative)
  et n'est donc pas visible. Le paramètre `wave_T` reste utilisable via l'API.
- La fenêtre matplotlib n'est pas utilisable dans Docker (pas d'écran) ; seules les fonctions et l'API le sont.
