# Machine Learning Assignment 2

Two independent coursework implementations of Titanic survival and heart disease classification. Each folder pairs a notebook with a small Streamlit interface and saved models.

| Version | Notebook | App |
| --- | --- | --- |
| 084 | [Assignment2.ipynb](084/Assignment2.ipynb) | [App.py](084/App.py) |
| 130 | [Assignment2-SP24-BSE-130.ipynb](SP24-BSE-130-ML-A2/Assignment2-SP24-BSE-130.ipynb) | [app.py](SP24-BSE-130-ML-A2/app.py) |

## Run either app

From the repository root, choose one folder and run its commands in a Python environment.

```sh
cd 084
python -m pip install -r requirements.txt
python -m streamlit run App.py
```

```sh
cd SP24-BSE-130-ML-A2
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use the local URL printed by Streamlit. Keep the model files with the app from the same folder. Open the corresponding notebook to review data preparation and training.

The heart disease output is for coursework demonstration only.
