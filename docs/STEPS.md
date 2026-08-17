# AgriSense AI — What To Do, Step by Step

You already have the full project skeleton with working code. Follow these
steps in order in VS Code.

## Step 1 — Open the project
1. Unzip `agrisense-ai.zip` somewhere on your machine.
2. In VS Code: File → Open Folder → select `agrisense-ai`.
3. Open a terminal: `` Ctrl+` `` (or View → Terminal).

## Step 2 — Set up Python environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
In VS Code, press `Ctrl+Shift+P` → "Python: Select Interpreter" → choose the
one inside `venv/`.

## Step 3 — Get your API keys
- Gemini: console.cloud.google.com or aistudio.google.com → create an API key
- OpenWeather: openweathermap.org/api → free tier API key

```bash
cp .env.example .env
```
Open `.env` in VS Code and paste in both keys.

## Step 4 — Get the dataset
1. Download "PlantVillage Dataset" from Kaggle.
2. Unzip it so you end up with folders like:
   ```
   data/raw/Tomato___Early_blight/
   data/raw/Tomato___healthy/
   data/raw/Potato___Late_blight/
   ...
   ```
   (If the zip has an extra nested folder, move the class folders directly
   under `data/raw/`.)

## Step 5 — Train the model
```bash
python -m src.cv_model.train
```
- On CPU this can take a while. If it's too slow: open Google Colab, upload
  `src/cv_model/train.py` and your dataset (or mount Google Drive), run it
  there with a free GPU, then download `crop_disease_model.keras` and
  `class_names.txt` back into your local `models/` folder.
- When done you'll have `models/crop_disease_model.keras` and
  `models/class_names.txt`.

## Step 6 — Check it works
```bash
python -m src.cv_model.predict data/raw/Tomato___Early_blight/<pick_any_image>.JPG
```
You should see a printed prediction + confidence.

## Step 7 — Generate evaluation metrics (for your report)
```bash
python -m src.cv_model.evaluate
```
This prints precision/recall/F1 per class and saves a confusion matrix
image to `docs/confusion_matrix.png`.

## Step 8 — Test the agent alone
```bash
python -m src.agent.agent
```
This sends a sample diagnosis through Gemini and the tools, and prints the
farmer-facing advice. If this fails, double check your `GEMINI_API_KEY` in
`.env` and that `python-dotenv` installed correctly.

## Step 9 — Run the full backend
```bash
uvicorn src.api.main:app --reload
```
Open `http://localhost:8000/docs` in your browser — this is FastAPI's
built-in test page. Click `/diagnose` → "Try it out" → upload a leaf image,
fill in city/crop/language → Execute. You should get back JSON with
disease, confidence, and advice.

## Step 10 — Use the frontend
Open `frontend/index.html` directly in your browser (double-click it, or
right-click → "Open with Live Server" if you have that VS Code extension).
Make sure the backend from Step 9 is still running in a terminal.

## Step 11 — Firebase (optional but recommended for your report)
1. console.firebase.google.com → create project.
2. Enable Firestore Database (test mode is fine for a student project).
3. Project settings → Service accounts → Generate new private key →
   save the downloaded file as `src/api/firebase-key.json`.
4. In `src/api/main.py`, uncomment the three Firebase-related blocks
   (marked clearly with comments).
5. Restart the backend — each diagnosis now gets logged to Firestore, which
   you can show in your demo/viva as "data persistence."

## Step 12 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial AgriSense AI project"
git branch -M main
git remote add origin https://github.com/<your-username>/agrisense-ai.git
git push -u origin main
```
Your `.env` and `firebase-key.json` are already excluded via `.gitignore`
so your keys won't leak.

## Step 13 — Deploy (for your final demo)
- Simplest: keep it running locally during your viva/demo (uvicorn +
  frontend open in browser) — this is completely acceptable for most
  final-year demos.
- If you want a public URL: deploy the FastAPI backend on an AWS EC2 free
  tier instance, and the frontend on Firebase Hosting
  (`firebase deploy` after `firebase init hosting`, pointing at
  `frontend/`).

## Step 14 — Report checklist
- [ ] Classification report + confusion matrix (Step 7 output)
- [ ] Screenshot of the agent choosing different tools for different inputs
- [ ] Architecture diagram (ask me to generate this)
- [ ] Small user study: 5–10 people try the app, rate advice usefulness
- [ ] Limitations section: lab-condition dataset vs real field photos,
      placeholder market-price data, weather API coverage

---

If anything errors out at any step, paste the exact error message back to
me and I'll fix it directly in the relevant file.
