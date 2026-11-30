# Landing Zone Finder (PROTOTYPE, simulated data)
CV + code scoring + LLM briefing to rank emergency landing sites for AAM aircraft / EMS.

Run: `pip install -r requirements.txt && PYTHONPATH=backend uvicorn app:app --app-dir backend` -> http://localhost:8000
Tests: `cd tests && pytest`   Eval: `cd backend && python eval.py`

## Pipeline
1. `segment.py` (CV): per-pixel land cover + confidence. Baseline is spectral rules; swap in a trained model at `segment()`.
2. `scoring.py` (code): slope, inscribed clear circle, obstacle buffer, approach path, wind, glide range. No LLM math.
3. `briefing.py` (LLM, Gemini on Vertex): summarizes computed facts only; output validated (cited ids + numbers must exist in facts) else template fallback.
4. UI: map, ranked zones, score breakdown, timestamps, flags, human CONFIRM button, disclaimer banner.

## Responsible-AI checklist
- Grounded/cited: briefing cites [S#] sites + data source/date. Validator rejects invented numbers/ids.
- Calculations in code: scoring.py. Human decides: CONFIRM required.
- Missing/stale data: wind missing or imagery date unknown/>2y -> UNVERIFIED + score cap (toggle in UI).
- Uncertainty/timestamps shown; simulated data labeled; prototype banner.
- Inputs validated (pydantic bounds); prompt-injection tests in tests/test_all.py.
- No secrets in repo: use Cloud Run service account / Secret Manager. Set GOOGLE_CLOUD_PROJECT to enable Gemini.
- Test set: eval.py is on SIMULATED scenes (optimistic). TODO: hand-label ~100 real NAIP tiles and report those.

## Terrains
Terrain dropdown: simulated suburb / city / campus / forest, plus any REAL tile in data/tiles (e.g. `py fetch_tiles.py --floridapoly`, then restart the server). Real tiles are UNVERIFIED until a trained model is in use (`set LZF_USE_MODEL=1`).

## Labeling + real accuracy (do this for the test-set checklist item)
1. `cd backend && py fetch_tiles.py --n 60` (downloads real NAIP tiles; needs internet, untested in build sandbox)
2. Start the server, open http://127.0.0.1:8000/label, label ~25 points per tile (keys 1-5). Aim for 400+ points; click the image to add water/building/pavement points.
3. `cd backend && py train_eval.py` -> trains a RandomForest on your labels, writes `backend/model.joblib` and `report.md` (precision/recall on held-out tiles).
4. Run the app with `set LZF_USE_MODEL=1` to use the trained model. Report the numbers from report.md.
Pipeline smoke test with SIMULATED labels: `set LZF_DATA=data_fake && py dev_fake_data.py 16` (numbers from this are NOT real).

## TODO before demo
- Wire data_fetch.py (NAIP, 3DEP, NWS) - untested offline; verify endpoints.
- Replace baseline segmenter with a model trained on real labeled tiles.
- Deploy: `gcloud run deploy --source . --region us-central1`; set a budget alert first.
