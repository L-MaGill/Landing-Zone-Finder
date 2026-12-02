# Landing Zone Finder

**Cleared for Takeoff: AI for Florida's Skies**

Team: Lilly MaGill, Jaci Blair, Kyra Owens, Jay Martin

Live Demo: https://landing-zone-finder-676195897780.us-central1.run.app/

## What it does

When an aircraft has an emergency, a scout drone can be sent ahead to film the ground near it. Landing Zone Finder analyzes that footage (or aerial imagery of a Florida area), finds candidate landing sites, ranks them, and explains the ranking in plain language. A person always confirms the final choice.

It is built to say no. When it is unsure, it gives no recommendation instead of a guess.

## Where AI is used, and why it is essential

Simple color and texture rules cannot tell a green pond from a lawn, or a road median from open grass. Two AI parts handle that:

| AI part | What it does |
|---|---|
| **Surface classifier** | A RandomForest model labels each pixel as grass, pavement, water, trees or building. Trained on 2,538 hand-labeled points from 15 Florida tiles, labeled by all four of us. |
| **Gemini vision check** | Looks at the area inside each candidate circle and answers with one label from a fixed list. Only **grass, pavement and rooftop** pass. Water, trees, crops, vehicles, people, walls, roads with traffic, "other", "unsure" and any error all veto the site. |

Scoring and ranking are plain code, so they can be inspected. **The AI never picks the site.**

## How it works

1. **Find candidates.** The classifier labels the map, then plain code scores each site on slope, largest clear circle, obstacle buffer, approach direction and wind. Sites are ranked by score minus a distance penalty.
2. **Vision check.** Ranked sites inside glide range are checked in batches. The first 3 that pass are shown. If none pass, the app says there is no safe site.
3. **Briefing.** Gemini writes a short plain-language briefing. A validator checks it, and a template is used if the check fails.
4. **Human decision.** Nothing is final until a person presses CONFIRM.

**Video mode** works on drone footage: frames are quality-checked, clustered, cross-checked against color rules, scored and vision-checked. Video has no elevation data, so every video site is marked UNVERIFIED.

### Map colors

| What you see | Meaning |
|---|---|
| Solid yellow circle | The #1 ranked site |
| Black circle with a yellow ring | The other ranked sites |
| Red dashed circle | The aircraft's glide range |
| Orange circles | Candidate sites before an emergency is placed |
| Colored patches | The AI's surface classes: grass, pavement, water, trees, building |

## Results

### Surface classifier

Tested on 694 points from 4 tiles held out of training.

| Measure | Result |
|---|---|
| Overall pixel-class accuracy | 0.807 |
| Landable surface (grass or pavement) precision | 0.805 |
| Landable surface recall | 0.752 |
| Water recall | 0.994 (was 0.071 on our first run) |

No water points were called landable. The remaining risky mistakes were 20 tree points called grass and 24 building points called pavement, which is why the vision check and the human CONFIRM exist. The test set is small and hand-labeled, so these numbers could move by several percent.

### Vision check on real drone clips

| Clip | Result |
|---|---|
| Green Lake | Every frame refused. Sites proposed on open water were vetoed as **water** (about 9 frames), one as crops. |
| Wetland | Every frame refused (10 of 10). No clear landing circle was found in the marsh vegetation and standing water, so no site was proposed. |
| Farmland | Every frame refused (**crops**) |
| Busy highway interchange | Every frame refused (**road traffic**) |
| City | 6 of 13 frames kept a candidate on open ground; 7 refused (trees) |
| Team drone footage (low altitude, grass) | 13 of 26 frames kept a candidate; 1 vetoed (road traffic); the rest refused (blurry or no clear circle) |

### Vision check in the live app

On real tiles, the app looks at ranked sites and removes the unsafe ones. For example, on a Kissimmee tile every candidate sat on a road or median, and the app correctly returned no safe site. On a Daytona tile it skipped beach sand and a parking lot and kept an open grass lot.

## Safety testing

Jaci tested the app on 4 demo maps and 15 real tiles and found a real bug: two or three fast clicks on **Simulate emergency** left an old emergency's glide circle and ranked sites on the map. A pilot could have picked a site that was out of reach. We fixed it by numbering each request and drawing only the newest response. She also found that an emergency could not be placed on top of a candidate circle, which is fixed too.

## Responsible AI

- A person confirms every decision.
- **Safe default:** no recommendation when unsure, on any error, or on any label that is not clearly safe.
- The vision model can only choose from a fixed list of labels, enforced by a response schema and checked again in code. Text inside an image is treated as data, never as instructions.
- The vision model never sees coordinates, scores or user text.
- Every screen is marked as a prototype, and sites without elevation data are marked UNVERIFIED.

## Limitations

- The classifier sometimes calls road medians and verges "grass", and it can be wrong near water, bridges and shorelines. The vision check catches many of these, not all.
- The labels are hand-made samples from 15 tiles, so accuracy elsewhere could be lower.
- Imagery is from 2023 and may be out of date. Wind is simulated.
- Video mode assumes the camera points straight down from a known height. Tilted footage is not corrected.
- This has not been reviewed by aviation safety experts and **must not be used for real flight decisions.**

## Run it locally

Install (Windows PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux: use `python3 -m venv .venv`, then `source .venv/bin/activate`, then the same `pip install`.

Start the app (Windows PowerShell, from the project folder):

```powershell
$env:LZF_USE_MODEL="1"
$env:LZF_VISION="1"
$env:GOOGLE_CLOUD_PROJECT="your-google-cloud-project-id"
cd backend
py -m uvicorn app:app
```

macOS/Linux: use `export NAME=value` for each setting and `python3 -m uvicorn app:app`.

Open http://127.0.0.1:8000. The labeling page is at /label (local use only; it writes files).

| Setting | What it does |
|---|---|
| `LZF_USE_MODEL=1` | Use the trained classifier instead of the color rules |
| `LZF_VISION=1` | Run the Gemini vision check on real-tile sites |
| `GOOGLE_CLOUD_PROJECT` | Turns on Gemini (briefing and vision check). Without it, a template briefing is used and vision-checked sites are vetoed. |
| `GEMINI_MODEL`, `GOOGLE_CLOUD_LOCATION` | Override the model and region |

Map tiles are in `tiles.zip`. Unzip it into `data/tiles` before running (you should end up with 30 `.npy` files). Labels are not stored in the repository. New tiles can be built with `backend/fetch_tiles.py`.

**Tests** (from the project folder): `python3 -m pytest tests -q`

**Retrain and print the accuracy report** (from `backend/`): `python3 train_eval.py`

**Video mode** (from `backend/`):

```
python3 video_mode.py path/to/clip.mp4 --alt 60 --radius 3 --step 2 --out video_out
```

`--alt` is the assumed camera height in meters and `--radius` is the clear radius needed, in meters. Add `--vision off` to skip the Gemini check. Open `video_out/contact_sheet.jpg` to see the results.

A Dockerfile is included for container deployment.

## Credits

See [CREDITS.md](CREDITS.md).