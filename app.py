"""Streamlit dashboard for the fraud project.

Run from the project root:

    streamlit run app.py

Pages
-----
* Score a transaction : change a few fields, see the fraud probability
* Model performance   : compare the baselines on the holdout
* Data insights       : interactive EDA charts built with Plotly
* About               : dataset, split and limitations
"""
# TODO (M5, dashboard owner): build the pages above.
# The functions they need already exist in scripts_folder/src (see TEAM_TASKS.md):
#   predict_proba, validate_schema, compute_metrics, decide, threshold_sweep, explain.
# Add `sys.path.insert(0, "scripts_folder")` at the top, then `from src.model import predict_proba`.
