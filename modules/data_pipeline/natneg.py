import numpy as np
import torch
from torch.utils.data import Sampler


def noun_key(diagram):
    # the caption's nouns (boxes with a single 'n' wire), sorted: 'the open door and the crouched man' -> ('door', 'man')
    nouns = sorted(str(box[0]).lower() for box in diagram if len(box) > 2 and list(box[2]) == ['n'])
    return tuple(nouns) if nouns else None


class NounGroupBatchSampler(Sampler):
    # Natural hard negatives (no synthetic captions): each batch is packed with groups of up to group_size rows that share
    # the true caption's nouns but come from different images with different captions, so the in-batch InfoNCE negatives of
    # a row include real images of the same objects with other attributes/relations. Rows without partners fill the rest.
    # Within a group no image and no caption repeats (a repeated caption would be a false negative). Batches are shuffled;
    # a new packing is drawn on every pass (epoch) from an RNG seeded once from torch's global RNG (so --seed fixes it).
    def __init__(self, diagrams, captions, images, batch_size, group_size=4, drop_last=False):
        self.batch_size, self.group_size, self.drop_last = batch_size, group_size, drop_last
        self.captions, self.images = list(captions), list(images)
        self.groups = {}
        for i, d in enumerate(diagrams):
            k = noun_key(d) if isinstance(d, (list, tuple)) else None
            self.groups.setdefault(k if k is not None else ('__row', i), []).append(i)
        self.rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        n_multi = sum(len(v) for v in self.groups.values() if len(v) > 1)
        print(f"NounGroupBatchSampler: {len(self.captions)} rows, {len(self.groups)} noun keys, {n_multi} rows share "
              f"their nouns with another row; group_size {group_size}, batch_size {batch_size}")

    def _pieces(self):
        pieces = []
        for idx in self.groups.values():
            idx = list(self.rng.permutation(idx))
            while idx:
                piece, caps, imgs, rest = [], set(), set(), []
                for i in idx:
                    if len(piece) < self.group_size and self.captions[i] not in caps and self.images[i] not in imgs:
                        piece.append(i); caps.add(self.captions[i]); imgs.add(self.images[i])
                    else:
                        rest.append(i)
                pieces.append(piece); idx = rest
        return pieces

    def __iter__(self):
        pieces = self._pieces()
        order = self.rng.permutation(len(pieces))
        batch, caps = [], set()
        batches = []
        for p in order:
            piece = pieces[p]
            if len(batch) + len(piece) > self.batch_size or caps & {self.captions[i] for i in piece}:
                if batch:
                    batches.append(batch)
                batch, caps = [], set()
            batch += piece; caps |= {self.captions[i] for i in piece}
        if batch and not (self.drop_last and len(batch) < self.batch_size):
            batches.append(batch)
        for b in self.rng.permutation(len(batches)):
            yield [int(i) for i in batches[b]]

    def __len__(self):
        # approximate (the packing varies per pass); used only for progress bars
        return max(1, -(-len(self.captions) // self.batch_size))
