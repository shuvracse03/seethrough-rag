# Frontend

A Streamlit interface over the backend's REST API. It never reads the database itself.

```bash
# from frontend/, with the backend (API and worker) already running
pip install -r requirements.txt
streamlit run streamlit_app.py          # http://127.0.0.1:8501
```

Set `BACKEND_URL` if the API is not on `http://127.0.0.1:8000`.

| Screen | What you can do |
|---|---|
| Documents | Upload, delete, process again, build an index, read a document's chunks |
| Playground | Ask, set how many chunks to retrieve and keep, and inspect each stage |
| Evaluation | Import questions, compare pipelines, choose k, open any answer's stages |
| Glossary | Look up the strategies and metrics |

```
streamlit_app.py    top bar and navigation
views/              one file per screen
api_client.py       every call to the backend
run_trace.py        a run's trace, turned into what each stage shows
query_settings.py   controls <-> API settings
scoring.py          averages of the metrics at the chosen k
ui.py               styles and shared pieces
```

Test with `pytest` and `ruff check .` from this folder.

`design.html` is the approved mockup, and `design-options.html` the earlier alternatives.
