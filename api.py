'''
Back-end FastAPI pour les simulateurs de signaux physiologiques.

Lancer en local :
    py -m uvicorn api:app --reload
puis ouvrir http://127.0.0.1:8000/docs pour tester les routes.

Pour l'intégrer dans l'application existante, dans son main.py :
    from api import router
    app.include_router(router)

Routes (pour chaque signal : capno, abp, spo2, ecg) :
    GET  /api/<signal>/config            paramètres par défaut, bornes, presets
    POST /api/<signal>/generate          corps JSON = paramètres -> données de la courbe
    POST /api/<signal>/export?fmt=csv    corps JSON = paramètres -> fichier CSV ou JSON
'''

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import Response

import capnography
import ecg
import pression_arterielle
import spo2

# nom dans l'URL -> (module, fonction generate, fonction export)
SIGNALS = {
    "capno": (capnography, capnography.generate_capno, capnography.export_capno),
    "abp": (pression_arterielle, pression_arterielle.generate_abp, pression_arterielle.export_abp),
    "spo2": (spo2, spo2.generate_spo2, spo2.export_spo2),
    "ecg": (ecg, ecg.generate_ecg, ecg.export_ecg),
}

router = APIRouter(prefix="/api")


def add_routes(name, module, generate, export):
    '''Crée les 3 routes (config, generate, export) d'un signal'''

    @router.get(f"/{name}/config", tags=[name])
    def config():
        '''Paramètres par défaut, bornes des curseurs et presets cliniques'''
        return {
            "defaults": module.DEFAULT_PARAMS,
            "specs": module.PARAM_SPECS,
            "presets": getattr(module, "PRESETS", {}),   # l'ECG n'a pas de presets
        }

    @router.post(f"/{name}/generate", tags=[name])
    def generate_route(params: dict[str, float] | None = None):
        '''Génère la courbe. Corps JSON : {"param": valeur, ...} (champs optionnels)'''
        try:
            return generate(params)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @router.post(f"/{name}/export", tags=[name])
    def export_route(fmt: str = "csv", params: dict[str, float] | None = None):
        '''Génère la courbe et la renvoie en fichier à télécharger (?fmt=csv ou ?fmt=json)'''
        try:
            content = export(generate(params), fmt)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        media = "text/csv" if fmt == "csv" else "application/json"
        return Response(
            content=content,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{name}.{fmt}"'},
        )


for _name, (_module, _generate, _export) in SIGNALS.items():
    add_routes(_name, _module, _generate, _export)


# Application autonome pour tester en local.
# Dans l'application du projet, n'importer que `router` (voir en haut du fichier).
app = FastAPI(title="Simulateurs de signaux physiologiques")
app.include_router(router)
