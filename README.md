# tracking-barbell-exercises

This project is based on the data science course by Dave Ebbelaar:
- YouTube playlist: https://www.youtube.com/playlist?list=PL-Y17yukoyy0sT2hoSQxn1TdV0J7-MX4K

This repository uses a Conda environment defined in `environment.yml`.

## Conda Setup

1. Create the environment:
   ```bash
   conda env create -f environment.yml
   ```
2. Activate it:
   ```bash
   conda activate tracking-barbell-exercises
   ```
3. Verify Python:
   ```bash
   python --version
   ```

If the environment already exists, update it with:
```bash
conda env update --file environment.yml --prune
```

## Jupyter in VS Code

Register the Conda environment as a notebook kernel:

```bash
python -m ipykernel install --user --name tracking-barbell-exercises --display-name "Python (tracking-barbell-exercises)"
```

In VS Code:
- Open a notebook in `notebooks/`
- Select the `Python (tracking-barbell-exercises)` kernel

## Useful Commands

- Run scripts:
  ```bash
  python -m src.features
  ```
- Run the full pipeline:
  ```bash
  python -m src
  ```

Note: to run the full pipeline without opening Matplotlib windows, set the backend via env var:
```bash
MPLBACKEND=Agg python -m src
```
