"""Train the existing spatial corner CNN from the team's UC3M manifest.

Frozen OCR is not trained. Existing train/val assignments are required;
test images are never loaded. This first stage uses real corner annotations.
Synthetic calibrated yaw sweeps belong in the shared degradation pipeline.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from train_corner_regressor import TinyCornerRegressor, evaluate


class PublicCorners(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = root, rows
        self.cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if index in self.cache:
            return self.cache[index]
        row = self.rows[index]
        path = self.root / row['path']
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        h, w = image.shape[:2]
        if min(h, w) < 2:
            raise ValueError('Image too small')
        points = np.asarray([float(v) for v in row['corners'].replace(',', ' ').split()], np.float32).reshape(4, 2)
        if not np.isfinite(points).all() or not cv2.isContourConvex(points) or cv2.contourArea(points) < 1:
            raise ValueError('Invalid corners for ' + row['image_id'])
        target = points / np.float32([w-1, h-1])
        if (target < 0).any() or (target > 1).any():
            raise ValueError('Corners outside crop for ' + row['image_id'])
        rgb = cv2.cvtColor(cv2.resize(image, (160, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        result = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()/255, torch.from_numpy(target.flatten())
        self.cache[index] = result
        return result


def split_rows(manifest):
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'image_id', 'path', 'plate_id', 'split', 'source', 'corners'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Missing required UC3M manifest columns')
    rows = [r for r in rows if r['source'] == 'uc3m']
    identities, paths, ids = {}, {}, set()
    for r in rows:
        if r['split'] not in ('train', 'val', 'test') or not r['plate_id'].strip():
            raise ValueError('Missing identity or invalid split')
        if r['image_id'] in ids:
            raise ValueError('Duplicate image_id')
        ids.add(r['image_id'])
        for key, seen in ((r['plate_id'], identities), (r['path'], paths)):
            if key in seen and seen[key] != r['split']:
                raise ValueError('Identity/path leakage across splits; preserve team split and resolve before training')
            seen[key] = r['split']
    grouped = {s: [r for r in rows if r['split'] == s] for s in ('train', 'val')}
    if any(not group for group in grouped.values()):
        raise ValueError('Both train and val must be nonempty')
    return grouped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=.001)
    p.add_argument('--seed', type=int, default=253)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--init', type=Path, help='Optional existing spatial-model checkpoint for fine-tuning')
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit('Use a fresh output directory')
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.learning_rate <= 0:
        raise SystemExit('Training parameters must be positive')
    grouped = split_rows(args.manifest)
    print('Train/val counts:', {s: len(rows) for s, rows in grouped.items()}, flush=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    datasets = {s: PublicCorners(args.data_root, rows) for s, rows in grouped.items()}
    # Validate all train/val inputs before creating output or starting training.
    for dataset in datasets.values():
        for i in range(len(dataset)):
            dataset[i]
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=s=='train') for s, ds in datasets.items()}
    model = TinyCornerRegressor().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True)['model_state'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.0001)
    loss_fn = torch.nn.SmoothL1Loss(beta=.02)
    args.output.mkdir(parents=True)
    best, history = float('inf'), []
    for epoch in range(args.epochs):
        model.train(); total = 0.; count = 0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y); loss.backward(); optimizer.step()
            total += loss.item()*len(x); count += len(x)
        mean, p95 = evaluate(model, loaders['val'], device)
        record = dict(epoch=epoch+1, train_loss=total/count, val_corner_mae_px=mean, val_corner_p95_px=p95)
        history.append(record); print(json.dumps(record), flush=True)
        if mean < best:
            best = mean
            torch.save(dict(model_state=model.state_dict(), canvas_width=160, canvas_height=96,
                            seed=args.seed, best_val_corner_mae_px=best), args.output/'best.pt')
        metadata = dict(history=history, device=str(device), counts={s: len(ds) for s, ds in datasets.items()},
                        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                        seed=args.seed, learning_rate=args.learning_rate, batch_size=args.batch_size,
                        initialization=str(args.init) if args.init else 'random', test_evaluated=False)
        (args.output/'training.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
