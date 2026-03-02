# tracking-barbell-exercises

This project is based on the data science course by Dave Ebbelaar:
- YouTube playlist: https://www.youtube.com/playlist?list=PL-Y17yukoyy0sT2hoSQxn1TdV0J7-MX4K

The project has been adapted to a poetry managed environment from the original
one based on Anaconda.

## Poetry Setup

1. Configure Poetry to create the virtual environment inside the project:
   ```bash
   poetry config virtualenvs.in-project true
   ```
2. Install dependencies:
   ```bash
   poetry install
   ```
3. Verify the environment:
   ```bash
   poetry run python --version
   ```

## Jupyter in VS Code

Register the Poetry virtualenv kernel:

```bash
poetry run python -m ipykernel install --user --name tracking-barbell-exercises --display-name "Python (tracking-barbell-exercises)"
```

In VS Code:
- Open a notebook in `notebooks/`
- Select the `Python (tracking-barbell-exercises)` kernel

## Useful Commands

- Run scripts:
  ```bash
  poetry run python -m src.features
  ```
- Run the full pipeline:
  ```bash
  poetry run python -m src
  ```
- Open virtualenv shell:
  ```bash
  poetry shell
  ```

Note: to run the full pipeline without opening Matplotlib windows, set the backend via env var:
```bash
MPLBACKEND=Agg poetry run python -m src
```
