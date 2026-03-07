## Project Setup Instructions
Follow the steps below to run the Automated Landslide Risk Prediction and Community Early Warning System locally.

## 1. Prerequisites
Make sure the following are installed on your system:
* Python 3.9 or higher
* Git
* pip (comes with Python)
  Recommended: Anaconda or Miniconda for environment management.

## 2. Download the Project
Clone the repository:

```bash
git clone <repository-url>
cd landslide_detection_updated
```

Or download the repository as a ZIP file and extract it.

## 3. Create Virtual Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install Dependencies

Run the following command from the project root directory:

```bash
pip install -r requirements.txt
```

This installs all required libraries for geospatial processing, model training, and the web backend.

## 5. Running the Web Application (Recommended)

From the project root directory run:

```bash
run.bat
```

This script automatically starts the backend server, launches the frontend server, and opens the application in the browser.
Open the application at:

```bash
http://127.0.0.1:5500/index.html
```

## 6. Manual Run (Alternative)

Start Backend:

```bash
cd src/Websight Application/backend
uvicorn app:app --reload
```

Backend runs at:

```bash
http://127.0.0.1:8000
```

Start Frontend (open a new terminal):

```bash
cd src/Websight Application/frontend
python -m http.server 5500
```

Open in browser:

```bash
http://127.0.0.1:5500/index.html
```

## 7. Optional: Running the Model Pipeline

If you want to reproduce the full model workflow, run the scripts in order.
Dataset preparation:

```bash
src/phase_d/step1_verify.py
src/phase_d/step3_extract_samples.py
src/phase_d/step4_spatial_split.py
```

Model training and prediction:

```bash
src/phase_e/step_1_train_model.py
src/phase_e/step_2_evaluate_model.py
src/phase_e/step_3_probability_map.py
src/phase_e/step_4_classify_susceptibility.py
src/phase_e/step_5_shap_explainability.py
```

The generated outputs will appear inside:

```bash
src/phase_e/
```

## 8. Output

The system generates:

* Landslide susceptibility probability map
* Classified susceptibility map
* Feature importance results
* SHAP explainability visualizations
* Interactive web visualization
