from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pfpredict.config import load_config
from pfpredict.datagen import AndesCaseGenerator
from pfpredict.predictor import EnsemblePredictor
from pfpredict.trainer import EnsembleTrainer
from pfpredict.utils import ensure_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ANDES + PyTorch reproduction for Bayesian post-fault trajectory prediction")
    sub = p.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate datasets from ANDES")
    p_gen.add_argument("--config", required=True)

    p_train = sub.add_parser("train", help="Train detector and SVDKR ensemble")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--data", required=True)
    p_train.add_argument("--workdir", required=True)
    p_train.add_argument("--plot", required=False, help="Path to save training loss curves (png)")

    p_pred = sub.add_parser("predict", help="Run ensemble prediction on one sample from an NPZ dataset")
    p_pred.add_argument("--config", required=True)
    p_pred.add_argument("--checkpoint", required=True)
    p_pred.add_argument("--data", required=True)
    p_pred.add_argument("--index", required=True, type=int)
    return p


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)

    if args.command == "generate":
        out = AndesCaseGenerator(config).generate()
        print("Generated:")
        for k, v in out.items():
            print(f"  {k}: {v}")
    elif args.command == "train":
        trainer = EnsembleTrainer(config, args.workdir)
        trainer.train(args.data, plot_path=args.plot)
        print(f"Training finished. Outputs saved to {args.workdir}")
    elif args.command == "predict":
        predictor = EnsemblePredictor(config, args.checkpoint)
        result = predictor.predict_from_npz(args.data, args.index)
        outdir = ensure_dir(Path(args.checkpoint) / "predictions")
        outpath = outdir / f"prediction_index_{args.index}.npz"
        np.savez_compressed(outpath, **result)
        print(f"Saved prediction to {outpath}")
        print(f"Predicted stable={bool(result['stable'][0])}")
        print(f"Predicted synchronization labels={result['s_pred']}")


if __name__ == "__main__":
    main()
