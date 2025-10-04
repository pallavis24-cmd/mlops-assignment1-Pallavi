import argparse
from sklearn.kernel_ridge import KernelRidge
from misc import load_boston, get_X_y, repeated_evaluate, save_results_csv, pretty_print

def kr_factory(kernel="poly", alpha=1.0, gamma=None):
    def _make():
        if gamma is None:
            return KernelRidge(kernel=kernel, alpha=alpha)
        return KernelRidge(kernel=kernel, alpha=alpha, gamma=gamma)
    return _make

def main(kernel: str = "poly", alpha: float = 1.0, gamma: float = None, repeats: int = 5, test_size: float = 0.2):
    df = load_boston()
    X, y = get_X_y(df)
    factory = kr_factory(kernel=kernel, alpha=alpha, gamma=gamma)
    stats = repeated_evaluate(factory, X, y, repeats=repeats, test_size=test_size, random_seed=321)
    name = f"KernelRidge_{kernel}_a{alpha}_g{gamma}"
    save_results_csv(name, stats)
    pretty_print(name, stats, n_show=8)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", type=str, default="poly", choices=["linear","poly","rbf","sigmoid","cosine"])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()
    main(kernel=args.kernel, alpha=args.alpha, gamma=args.gamma, repeats=args.repeats, test_size=args.test_size)
