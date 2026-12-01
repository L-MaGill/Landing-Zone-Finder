Landing Zone Finder

Cleared for Takeoff: AI for Florida's Skies

Team: Lilly MaGill, Jaci Blair, Kyra Owens, Jay Martin

What it does

When an aircraft needs to land in an emergency, Landing Zone Finder looks at aerial imagery of a Florida area, finds candidate landing sites, ranks them, and explains the ranking in plain language. A person always confirms the final choice.

The system is built to say no. When it is unsure, it gives no recommendation instead of a guess.

Where AI is used (and why it is essential)

Simple color and texture rules cannot tell a green pond from a lawn, or farmland from grass. Two AI components handle that:

Surface classifier. A RandomForest model labels each pixel as grass, pavement, water, trees or building. It was trained on 2,538 hand-labeled points from 15 Florida map tiles, labeled by all four team members.

Gemini vision check (video mode). For every candidate site found in drone video, a vision model looks at the area inside the circle and may answer with only one label from a fixed list. Only grass, pavement and rooftop pass. Water, trees, crops, vehicles, people, walls, roads with traffic, "other", "unsure" and any error all veto the site.

Scoring and ranking are done in plain code, so they can be inspected. The AI never picks the site.

How it works
Scoring: slope, largest clear circle, obstacle buffer, approach direction and wind. Sites are ranked by score minus a distance penalty.

Briefing: Gemini writes a short plain-language briefing. A validator checks it, and a template is used if the check fails.

Human in the loop: nothing is final until a person presses CONFIRM.

Video mode: frames are checked for quality, clustered with unsupervised KMeans, cross-checked against color rules, and scored. Video has no elevation data, so every video site is marked UNVERIFIED and its score is capped.

Map colors
Solid yellow circle: the #1 ranked site. Black circle with a yellow ring: the other ranked sites.

Red dashed circle: the aircraft's glide range.

Colored patches: the AI's surface classes (grass, pavement, water, trees, building).
Results

Surface classifier, tested on 694 points from 4 tiles held out of training:

Measure	Result
Overall pixel-class accuracy	0.807
Landable surface (grass or pavement) precision	0.805
Landable surface recall	0.752
Water recall	0.994 (was 0.071 on our first run)

No water points were called landable. The remaining risky mistakes were 20 tree points called grass and 24 building points called pavement, which is why the vision check and human CONFIRM exist. The test set is small and hand-labeled, so these numbers could move by several percent.

Video mode with the Gemini vision check, on real drone clips:

Clip	Result
Green swamp	every frame refused (water)
Farmland	every frame refused (crops)
Busy highway interchange	every frame refused (road traffic)
City and field	6 of 13 frames kept a candidate on open grass; 7 refused (trees)

The highway clip first slipped through as "pavement". We added a road_traffic veto and reran every clip to confirm nothing else changed.

Responsible AI
A person confirms every decision.

Safe default: no recommendation when unsure, on any error, or on any label that is not clearly safe.
The vision model can only choose from a fixed list of labels, enforced by a response schema and checked again in code. Text inside an image is treated as data, never as instructions.
The vision model never sees coordinates, scores or user text.
Every screen is marked as a prototype, and every video site is marked UNVERIFIED.

Limitations
Video mode assumes the camera points straight down from a known height and has no elevation data. Tilted footage is not corrected.
The labels are hand-made samples from 15 tiles, so accuracy on other places could be lower.
This has not been reviewed by aviation safety experts and must not be used for real flight decisions.

Run it locally
bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd backend
python3 -m uvicorn app:app       # Windows: py -m uvicorn app:app

Open the address uvicorn prints (by default http://127.0.0.1:8000). The labeling page is at /label.

Optional settings (environment variables):

LZF_USE_MODEL=1 uses the trained classifier instead of the color rules.
GOOGLE_CLOUD_PROJECT enables the Gemini briefing and the vision check. Without it, the template briefing is used and video candidates are vetoed by default.
GEMINI_MODEL and GOOGLE_CLOUD_LOCATION override the model and region.

Map tiles and labels are not stored in this repository (the data/ folder is gitignored). Tiles are built with backend/fetch_tiles.py.

Run the tests (from the project folder):

bash
python3 -m pytest tests -q

Retrain and print the accuracy report (from backend/):

bash
python3 train_eval.py

Run video mode on a clip (from backend/):

bash
python3 video_mode.py path/to/clip.mp4 --alt 60 --radius 3 --step 2 --out video_out

--alt is the assumed camera height in meters and --radius is the clear radius needed, in meters. Add --vision off to skip the Gemini check. Open video_out/contact_sheet.jpg to see the results.

A Dockerfile is included for container deployment.

Credits

See CREDITS.md.