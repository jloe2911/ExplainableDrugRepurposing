import argparse
import sys
from pathlib import Path

import numpy as np


DEFAULT_ETYPE = (
    "Compound",
    "DRUGBANK::treats::Compound:Disease",
    "Disease",
)
MODEL_VARIANTS = ("GCN", "GraphSAGE", "GAT")


def import_dependency(import_fn):
    try:
        return import_fn()
    except FileNotFoundError as exc:
        message = str(exc)
        if "graphbolt" in message.lower():
            raise RuntimeError(
                "DGL could not load its GraphBolt library for the installed PyTorch "
                "version. Reinstall the pinned project dependencies with "
                "`python -m pip install --force-reinstall -r requirements.txt`."
            ) from exc
        raise


def parse_etype(value):
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(
            'Expected edge type as "source_type,relation,destination_type".'
        )
    return tuple(parts)


def model_path(output_dir, variant, suffix=""):
    return output_dir / f"{variant}{suffix}"


def load_model(path):
    torch = import_dependency(lambda: __import__("torch"))
    import_dependency(lambda: __import__("src.gnn"))

    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def build_graph(data_path, etype2pred, split, n_node_features):
    dgl = import_dependency(lambda: __import__("dgl"))
    pd = import_dependency(lambda: __import__("pandas"))
    AddReverse = import_dependency(
        lambda: __import__("dgl", fromlist=["AddReverse"]).AddReverse
    )

    from src.gnn import split_train_test
    from src.utils import add_node_features, get_edge_dict, get_node_dict

    print(f"Loading data from {data_path}")
    df = pd.read_csv(data_path, sep="\t", header=None).dropna()

    print("Creating heterograph")
    node_dict = get_node_dict(df)
    edge_dict = get_edge_dict(df, node_dict)
    g = dgl.heterograph(edge_dict)
    g = AddReverse()(g)

    print("Adding node features")
    g, node_features = add_node_features(g, n_node_features=n_node_features)

    print("Splitting train/test graphs")
    g_train, g_test = split_train_test(g, etype2pred, split=split)
    return g, g_train, g_test, node_features


def train_models(args):
    torch = import_dependency(lambda: __import__("torch"))
    dgl = import_dependency(lambda: __import__("dgl"))

    Model = import_dependency(lambda: __import__("src.gnn", fromlist=["Model"]).Model)
    torch.manual_seed(args.seed)
    dgl.seed(args.seed)
    np.random.seed(args.seed)

    g, g_train, g_test, node_features = build_graph(
        args.data_path,
        args.etype,
        args.split,
        args.node_features,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trained_models = {}
    for variant in args.models:
        print(f"\nTraining {variant} for {args.epochs} epochs")
        model = Model(
            gnn_variant=variant,
            etypes=g.etypes,
            etype2pred=args.etype,
            g_train=g_train,
            g_test=g_test,
            node_features=node_features,
        )
        model._train(epochs=args.epochs)

        path = model_path(args.output_dir, variant, args.model_suffix)
        torch.save(model, path)
        trained_models[variant] = model
        print(f"Saved {variant} to {path}")

    return trained_models


def evaluate_models(args, trained_models=None):
    results = {}

    for variant in args.models:
        model = None if trained_models is None else trained_models.get(variant)
        path = model_path(args.output_dir, variant, args.model_suffix)

        if model is None:
            if not path.exists():
                raise FileNotFoundError(
                    f"Model file not found for {variant}: {path}. "
                    "Run with --mode train or choose the correct --output-dir/--model-suffix."
                )
            print(f"\nLoading {variant} from {path}")
            model = load_model(path)
        else:
            print(f"\nEvaluating trained {variant}")

        mrr, hits1, hits5, hits10 = model._eval(seed=args.seed)
        results[variant] = {
            "MRR": mrr,
            "Hits@1": hits1,
            "Hits@5": hits5,
            "Hits@10": hits10,
        }
        print(
            f"{variant}: MRR={mrr:.3f}, Hits@1={hits1:.3f}, "
            f"Hits@5={hits5:.3f}, Hits@10={hits10:.3f}"
        )

    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate DRKG GNN link prediction models."
    )
    parser.add_argument(
        "--mode",
        choices=("train", "eval", "both"),
        default="both",
        help="Whether to train models, evaluate saved models, or do both.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_VARIANTS,
        default=list(MODEL_VARIANTS),
        help="Model variants to train/evaluate.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("Input/DRKG/drkg.tsv"),
        help="Path to drkg.tsv. Only required for train/both modes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Output/GNNModels"),
        help="Directory for saved model files.",
    )
    parser.add_argument(
        "--model-suffix",
        default="",
        help='Optional suffix for model filenames, for example "_50e".',
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=500,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--split",
        type=float,
        default=0.8,
        help="Fraction of target edges used for training.",
    )
    parser.add_argument(
        "--node-features",
        type=int,
        default=100,
        help="Number of random node features.",
    )
    parser.add_argument(
        "--etype",
        type=parse_etype,
        default=DEFAULT_ETYPE,
        help='Target edge type as "source_type,relation,destination_type".',
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for train/test splitting and sampled-rank evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    trained_models = None
    if args.mode in ("train", "both"):
        trained_models = train_models(args)

    if args.mode in ("eval", "both"):
        evaluate_models(args, trained_models=trained_models)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
