# Credits

## Data
- Aerial imagery: USGS NAIP (public domain, U.S. Government work).
- Elevation: USGS 3DEP (public domain, U.S. Government work).
- Wind: simulated for this prototype. It is not real observation data.

## Test footage
Drone videos used to test video mode. They are not used to train the model.
Creator for the clips below: Free 4k Drone Video no Copyright (Hakaluki), YouTube.
The channel states the footage is free to use with credit and may not be resold.
- Green Lake: https://www.youtube.com/watch?v=ksvJ2jF8MOM
- City: https://www.youtube.com/watch?v=05RhvLqumj8
- Farmland: https://www.youtube.com/watch?v=6LtYPWXvbYI
- Road: https://www.youtube.com/watch?v=kfCFVslkyiA
- Wetland: https://www.youtube.com/watch?v=BHkcTfiSy5w
- kyra_drone: filmed by the team.

## Tools and libraries
- Gemini (via Google Vertex AI): briefing text and the vision safety check.
- scikit-learn: the land-cover segmentation model.
- OpenCV and NumPy: image and video processing.
- FastAPI and Uvicorn: backend.
- Leaflet: map interface.

## Team
Landing Zone Finder was built by Lilly, Jaci Blair, Kyra Owens and Jay Martin.
The team hand-labeled the training tiles. Jaci ran the safety testing.