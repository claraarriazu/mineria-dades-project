# mineria-dades-project
Mineria de dades: the Kaggle competition **ETR Travel Spending Prediction Challenge** (predicting `GASTOFI_TOTAL`).

## Getting the data
The data isn't committed, because the competition rules forbid redistributing it. After cloning:

1. Download `train.csv` and `test.csv` from the competition's **Data** tab on Kaggle.
2. Put them in `data/raw/`:
   ```
   data/raw/train.csv
   data/raw/test.csv
   ```

## Docs
- [docs/HANDOFF_WORKFLOW.md](docs/HANDOFF_WORKFLOW.md): **Start here for Dec 13 10:00 CET handoff**, current state, 5-stage iteration loop, and reproduction commands
- [docs/competition.md](docs/competition.md): competition description, metric, columns and rules
- [docs/data-notes.md](docs/data-notes.md): facts about the data
- [Trees and ensembles](docs/trees-and-ensembles.md): course PDFs on CART, random forests and boosting
- [Current model and validation](autoresearch/CURRENT.md): start here for the spending model and new experiments
- [Boosting sweeps](autoresearch/boosting.md): run commands for the earlier tree comparisons
- [AGENTS.md](AGENTS.md): conventions and context for AI agents (and for us)
