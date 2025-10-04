
import argparse
from sklearn.tree import DecisionTreeRegressor
from misc import load_boston, get_X_y, repeated_evaluate, save_results_csv, pretty_print

def model_factory():
    return DecisionTreeRegressor(random_state=42)

def main(repeats: int = 5, test_size: float = 0.2):
    df = load_boston()
    X, y = get_X_y(df)
    stats = repeated_evaluate(model_factory, X, y, repeats=repeats, test_size=test_size, random_seed=123)
    save_results_csv("DecisionTree_v2", stats)
    pretty_print("DecisionTree_v2", stats, n_show=8)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()
    main(repeats=args.repeats, test_size=args.test_size)

