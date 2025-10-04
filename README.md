
# Boston MLOps - Fresh Implementation

## Installation
1. Create venv:
   - Windows: `python -m venv venv` and `venv\Scripts\activate`
   - macOS/Linux: `python -m venv venv` and `source venv/bin/activate`

2. Install:
   `pip install -r requirements.txt`

## Run locally
- Decision Tree:
  `python train.py --repeats 5`
- Kernel Ridge:
  `python train2.py --kernel poly --alpha 1.0 --gamma 0.1 --repeats 5`

Outputs: `results_summary.csv` (contains mean +/- std metrics).

