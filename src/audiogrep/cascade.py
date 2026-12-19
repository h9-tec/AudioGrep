"""Query-conditioned early exit for direct scans of previously unseen audio."""

from __future__ import annotations

from . import acoustic, student


class Cascade:
    """Use the learned layer-8 head to decide which rows continue to layer 18.

    A rejected window contains zeros only for this query. Never add it to an
    archive or write it to a reusable feature cache.
    """

    layer = student.SOURCE_LAYER

    def __init__(self, model, pcm, threshold=0.36):
        if model.layer != student.TARGET_LAYER:
            raise ValueError("The learned early exit needs the layer-18 teacher.")
        self.model = model
        self.device = model.device
        self.head = student.load()
        self.threshold = threshold
        self.query = None
        self.windows = 0
        self.verified = 0
        # Capture both query representations during the same encoder pass.
        self.features = model.encode_fast([pcm], gate=self)[0]

    def select(self, projected):
        if self.query is None:
            self.query = acoustic._normalize(projected[0])
            return [0]
        # Avoid missing an event straddling two encoder chunks. DTW can stretch
        # a query by up to 2x and chunks share two seconds of context.
        keep = []
        for i, frames in enumerate(projected):
            self.windows += 1
            if len(self.query) > 12 or len(frames) < 2 * len(self.query):
                keep.append(i)
                continue
            _, _, confidence = acoustic._dtw(self.query @ acoustic._normalize(frames).T)
            if confidence >= self.threshold:
                keep.append(i)
        self.verified += len(keep)
        return keep

    def encode_fast(self, batch):
        return self.model.encode_fast(batch, gate=self)
