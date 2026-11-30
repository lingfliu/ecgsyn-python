# Physiological signal simulators: data export and integration

🇫🇷 [Français](SIMULATEURS.md) | 🇬🇧 English

This folder contains four synthetic physiological signal simulators.
Each one can be used in two ways:

1. **locally**, through an interactive matplotlib window (sliders, presets, buttons);
2. **in the web application** (FastAPI + Vue), through Python functions and a REST API.

| File | Signal | API name |
|---|---|---|
| `capnography.py` | Capnogram (exhaled CO2) | `capno` |
| `pression_arterielle.py` | Invasive arterial blood pressure (ABP) | `abp` |
| `spo2.py` | Pulse oximetry (plethysmogram + SpO2) | `spo2` |
| `ecg.py` | Electrocardiogram (ECGSYN) | `ecg` |
| `api.py` | FastAPI routes for the four signals | — |

---

## 1. Requirements

- Python **3.10 or later**
- Dependencies:

```
numpy
scipy
matplotlib
fastapi
uvicorn
```

> All four files import `matplotlib` when loaded, so it must also be installed on the back-end.

---

## 2. Local use (matplotlib window)

```bash
py capnography.py           # or pression_arterielle.py, spo2.py, ecg.py
```

Buttons available in every window:

| Button | Purpose |
|---|---|
| **Export data** | Exports the displayed curve as CSV **and** JSON |
| **Hide points / Show points** | Hides or shows the curve's control points (and their legend) |
| **Reset** | Resets every slider to its initial value |
| **New beats / New breaths** | Generates a new random curve with the same parameters |
| *Clinical presets* | Applies typical parameters for a clinical situation (not for ECG) |

### The "Export data" button

One click creates two timestamped files in the `exports/` folder
(created automatically **in the folder the script is launched from**):

```
exports/capno_20261130_142530.csv
exports/capno_20261130_142530.json
```

The paths of the created files are shown in green in the window. The exported data
matches exactly what is displayed (current time window and parameters).

---

## 3. Export formats

### CSV: one row per sample

The last marker column holds the control point's name, or stays empty for an ordinary sample.

| Signal | Columns |
|---|---|
| capno | `time_s, co2_mmHg, phase` |
| abp | `time_s, pressure_mmHg, mark` |
| spo2 | `time_s, pleth_pct_dc, mark, spo2_displayed_pct, sao2_true_pct, red, ir` |
| ecg | `time_s, ecg, peak` |

Example (`capno`):

```csv
time_s,co2_mmHg,phase
1.58,0.443,
1.59,0.748,Phase II start
1.6,1.256,
```

### JSON: parameters + readings + samples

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

Signal-specific fields:

| Signal | Curve(s) | Markers | `readings` |
|---|---|---|---|
| capno | `co2` | `phases` / `phase_labels` | `etco2`, `rr` |
| abp | `p` | `marks` / `mark_labels` | `sys`, `dia`, `map`, `hr`, `ppv` |
| spo2 | `pleth`, `spo2`, `sao2`, `red`, `ir` | `marks` / `mark_labels` | `spo2`, `pr`, `pi`, `sao2`, `alarm` |
| ecg | `ecg` | `peaks` / `peak_labels` (P, Q, R, S, T) | `hr` |

Markers are `-1` for an ordinary sample, otherwise the index in the label list.
A value that cannot be measured is `null` (e.g. `spo2` before the first beat).

---

## 4. Python use (no GUI)

Every file exposes the same functions (capnography example):

```python
from capnography import generate_capno, export_capno, save_capno

data = generate_capno({"rrmean": 20, "etco2": 45})   # partial parameters are accepted
print(data["readings"])                               # {'etco2': ..., 'rr': ...}

csv_text  = export_capno(data, "csv")                 # CSV text
json_text = export_capno(data, "json")                # JSON text
paths     = save_capno(data, folder="exports")        # writes both files, returns their paths
```

| Function / constant | Purpose |
|---|---|
| `generate_xxx(params)` | Parameters → data dictionary (JSON-serializable) |
| `export_xxx(data, fmt)` | Data → `"csv"` or `"json"` text |
| `save_xxx(data, folder)` | Writes the timestamped CSV + JSON files |
| `DEFAULT_PARAMS` | Default value of every parameter |
| `PARAM_SPECS` | Label, minimum and maximum of each adjustable parameter |
| `PRESETS` | Predefined clinical situations (not for ECG) |

`xxx` = `capno`, `abp`, `spo2` or `ecg`.

**Good to know:**
- An unknown or out-of-range parameter raises a `ValueError`.
- Same parameters (including `seed`) → **same curve**. For a new random curve, change `seed`.
- ABP: `sys` must be greater than `dia`.

---

## 5. Integration into the application (FastAPI)

### 5.1 Available routes

For each signal `{signal}` ∈ `capno`, `abp`, `spo2`, `ecg`:

| Method | Route | Body (JSON) | Response |
|---|---|---|---|
| GET | `/api/{signal}/config` | — | `defaults`, `specs`, `presets` (to build the UI) |
| POST | `/api/{signal}/generate` | parameters (optional) | curve data (JSON format above) |
| POST | `/api/{signal}/export?fmt=csv` | parameters (optional) | downloadable file (`fmt=csv` or `fmt=json`) |

Errors: unknown parameter, out-of-range value or invalid format → **HTTP 400** with a message in `detail`.

### 5.2 Test the API on its own

```bash
py -m uvicorn api:app --reload
```

Then open <http://127.0.0.1:8000/docs> to try every route in the browser.

### 5.3 Plug it into the project's back-end

1. Copy `capnography.py`, `pression_arterielle.py`, `spo2.py`, `ecg.py` and `api.py`
   into the back-end folder (next to `main.py`).
2. In the project's `main.py` (where `app = FastAPI()` is defined):

```python
from fastapi import FastAPI
from api import router              # ← add

app = FastAPI()
app.include_router(router)          # ← add, after app is created
```

3. Add `numpy`, `scipy` and `matplotlib` to `requirements.txt`.

> If the back-end is a package (e.g. `app/main.py`), adjust the imports:
> `from app.api import router`, and in `api.py` `from app import capnography, ...`.

### 5.4 Front-end (Vue)

**Development proxy**: the Vite dev server (port 5173) and FastAPI (port 8000) run on
different ports. In `vite.config.js`:

```js
export default defineConfig({
  // ...
  server: { proxy: { "/api": "http://localhost:8000" } },
})
```

In production (Docker), the reverse proxy (nginx, etc.) must forward `/api` to the back-end.

**Display a curve** (Plotly example):

```js
import axios from "axios"
import Plotly from "plotly.js-dist-min"

const { data } = await axios.post("/api/capno/generate", { rrmean: 20, etco2: 45 })
Plotly.newPlot("chart", [{ x: data.t, y: data.co2, mode: "lines" }])
```

**Build the sliders** from the configuration:

```js
const { data: config } = await axios.get("/api/capno/config")
// config.specs    -> { rrmean: { label, min, max }, ... } : one <input type="range"> per entry
// config.defaults -> initial values
// config.presets  -> "Clinical presets" buttons
// On every slider change: send the parameters to /generate again and redraw.
```

**"Export" button** (file download):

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

Send **the same parameters** (including `seed`) as for the display: the downloaded file
will then contain exactly the displayed curve.

**Hide the control points**: the markers (`phases`, `marks`, `peaks`) are part of the data;
just add or skip a marker trace in the chart depending on a boolean.

---

## 6. Known limitations

- `ecg.py`: the "T amplitude" slider is placed outside the matplotlib window (negative y position),
  so it is not visible. The `wave_T` parameter can still be set through the API.
- The matplotlib window cannot run inside Docker (no display); only the functions and the API can.
