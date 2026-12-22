"""Reproduce the styled figures from existing results without training."""
import runpy
from pathlib import Path

SCRIPTS=Path(__file__).resolve().parent
if __name__=='__main__':
    for name in ['analyze_data.py','summarize_baselines.py','summarize_improvements.py',
                 'v3_plot.py','v4_check.py','render_report_figures.py']:
        print('Redrawing:',name,flush=True)
        runpy.run_path(str(SCRIPTS/name),run_name='__main__')
