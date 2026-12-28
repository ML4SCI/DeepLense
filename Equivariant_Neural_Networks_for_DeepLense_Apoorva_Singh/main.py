#Import Dependencies

import argparse
import logging
import os
import shutil
import sys
import time

import torch
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import Pad, RandomRotation, Resize, ToTensor

from dataset import CustomDataset


def _str_to_bool(value):
    """Parse boolean CLI flags without `bool('False') -> True` pitfall."""
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {value!r}.")


# Selecting Device type to run the code
def get_device(use_cuda=True, cuda_idx=0):
    if use_cuda:
        if torch.cuda.is_available():
            if cuda_idx not in range(0, torch.cuda.device_count()):
                raise ValueError(
                    f"GPU index out of range. index lies in [0, {torch.cuda.device_count()})"
                )
            device = torch.device(f"cuda:{cuda_idx}")
        else:
            print("cuda not found, will switch to cpu")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    print(f"Using device = {device}")
    return device


def get_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("--use_cuda", type=_str_to_bool, default=True, help="True, if use cuda")
    parser.add_argument("--cuda_idx", type=int, default=0, help="cuda device index")
    parser.add_argument("--data_dir", type=str, default="images_f", help="Data directory")
    parser.add_argument("--sym_group", type=str, default="Circular", help="Symmetry Group")
    parser.add_argument("--use_CNN", type=_str_to_bool, default=False, help="True, if use simple convolution (ResNet18)")
    parser.add_argument("--epochs", type=int, default=30, help="Count of epochs")
    parser.add_argument("--N", type=int, default=4, help="N")
    parser.add_argument("--batch_size", type=int, default=64, help="batch_size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning Rate")
    parser.add_argument("--mode", type=str, default="Train", help="Training or Testing mode")
    parser.add_argument("--test_time", type=str, default="", help="Name of the folder containing the model")

    return parser


def init_logging_handler(log_dir, current_time, extra=""):
    run_dir = os.path.join(log_dir, current_time)
    os.makedirs(run_dir, exist_ok=True)

    stderr_handler = logging.StreamHandler()
    file_handler = logging.FileHandler(
        os.path.join(run_dir, f"log_{current_time}{extra}.txt")
    )
    logging.basicConfig(handlers=[stderr_handler, file_handler])
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    source_script = os.path.abspath(__file__)
    if os.path.isfile(source_script):
        shutil.copyfile(source_script, os.path.join(run_dir, "code.py"))

    return logger


def _bilinear_rotation(degrees: float) -> RandomRotation:
    if hasattr(transforms, "InterpolationMode"):
        return RandomRotation(
            degrees,
            interpolation=transforms.InterpolationMode.BILINEAR,
            expand=False,
        )
    return RandomRotation(degrees, resample=Image.BILINEAR, expand=False)


def build_transforms(use_cnn: bool):
    # Images are padded to 129x129 so odd-sized filters remain centered under stride-2 downsampling.
    pad = Pad((0, 0, 1, 1), fill=0)
    resize1 = Resize(387)
    resize2 = Resize(129)
    totensor = ToTensor()
    togray = transforms.Grayscale(num_output_channels=1)

    if use_cnn:
        transform_train = transforms.Compose([
            transforms.RandomCrop(128),
            pad,
            totensor,
            togray,
        ])
    else:
        transform_train = transforms.Compose([
            transforms.RandomCrop(128),
            pad,
            resize1,
            _bilinear_rotation(180),
            resize2,
            totensor,
            togray,
        ])

    transform_test = transforms.Compose([
        transforms.RandomCrop(128),
        pad,
        totensor,
        togray,
    ])
    return transform_train, transform_test


def main(argv=None):
    parser = get_parser()
    if argv is None:
        argv = sys.argv[1:]
    args, _ = parser.parse_known_args(argv)

    from trainer import ECNN

    if args.mode == "Train":
        current_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    else:
        current_time = args.test_time

    dataset_tag = os.path.basename(os.path.normpath(args.data_dir))[-1:]
    if not args.use_CNN:
        log_dir = f"Model_{dataset_tag}_{args.sym_group[0]}{args.N}"
    else:
        log_dir = f"Model_{dataset_tag}_CNN"

    logger = init_logging_handler(log_dir, current_time)
    logger.setLevel(logging.DEBUG)
    logging.debug(str(args))

    device = get_device(args.use_cuda, args.cuda_idx)
    model = ECNN(
        logger,
        log_dir=log_dir,
        current_time=current_time,
        n_classes=3,
        sym_group=args.sym_group,
        N=args.N,
        device=device,
        lr=args.lr,
        use_CNN=args.use_CNN,
        mode=args.mode,
    )

    transform_train, transform_test = build_transforms(args.use_CNN)
    trainset = CustomDataset(args.data_dir, "train", transform_train)
    testset = CustomDataset(args.data_dir, "test", transform=transform_test)

    train_loader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size)

    if args.mode == "Train":
        model.train(train_loader, test_loader, args.epochs)
        model.save_results()

    model.plot_ROC(testset, test_loader)
    model.plot_CM(testset, test_loader)


if __name__ == "__main__":
    main()

