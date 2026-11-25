# Released figures

`temporal_context/` contains the current score-map, abrupt-divergence, jump, conflict, restart, and complete-record path figures in PDF and PNG formats. `decisions/` contains the source jump and conflict panels copied into the current figure set by `src/plot_context.py`.

The figures can be regenerated from the released result tables with:

```bash
python src/plot_decisions.py
python src/plot_context.py
```
