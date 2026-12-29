"""Command line of the deployment (Atelier 2): run the model pipeline step by step, for one dataset or all 18.

Examples
    python main.py --dataset all                       # prepare + train + evaluate + save the 18 models
    python main.py --dataset D18 --step evaluate       # reload models/D18.joblib and evaluate it on the test set
    python main.py --dataset D5 --step predict         # predict the typical patient of D5
    python main.py --dataset D18 --step explain        # explain the first test patient of D18
"""

import argparse
import json

import model_pipeline as mp


def run(key: str, step: str) -> dict:
    X_train, y_train, X_test, y_test = mp.prepare_data(key)
    if step == "prepare":
        return {"dataset": key, "train": X_train.shape, "test": X_test.shape}
    if step in ("all", "train"):
        model = mp.train_model(key, X_train, y_train)
        mp.save_model(model, key)
    else:
        model = mp.load_model(key)
    if step in ("all", "train", "evaluate"):
        result = mp.evaluate_model(model, X_test, y_test)
        return {
            "dataset": key,
            "model": model.card_["model"],
            "confusion": result["confusion"],
            "balanced_accuracy": round(result["measures"]["Balanced accuracy"], 3),
            "sensitivity": round(result["sensitivity"], 3),
            "status": model.card_["status"]["code"],
        }
    if step == "predict":
        return mp.predict(model, mp.typical_record(key))[0]
    first = X_test[mp.in_range(key, X_test)].head(1)  # first test patient inside the accepted ranges
    return mp.explain(model, first.to_dict("records")[0])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Synaptix deployment · model pipeline")
    parser.add_argument("--dataset", default="all", help="D1 … D18 or all")
    parser.add_argument("--step", default="all", choices=["all", "prepare", "train", "evaluate", "predict", "explain"])
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    keys = mp.all_keys() if args.dataset == "all" else [args.dataset]
    results = []
    for key in keys:
        try:
            results.append(run(key, args.step))
        except mp.BlockedDatasetError as error:  # predict / explain on D6 or D15
            results.append({"dataset": key, "blocked": str(error)})
        print(json.dumps(results[-1], ensure_ascii=False, default=str))
    return results


if __name__ == "__main__":
    main()
