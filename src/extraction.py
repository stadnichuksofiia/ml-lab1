"""Крок 2 Лаби 2 — мультимодальна екстракція.

TextExtractor   — текст скарг CFPB: TfidfVectorizer(max_features=500) -> TruncatedSVD(5).
                  ЗАЛЕЖИТЬ від даних (словник, IDF, SVD-базис) -> лише всередині Pipeline на train.
SignalExtractor — ряд затримок платежів клієнта (Home Credit installments) як сигнал:
                  librosa zero_crossing_rate, spectral_centroid, mfcc(n_mfcc=13).
                  Безстановий: кожен ряд обробляється окремо, нічого не вчиться у fit.

Обидва стійкі до порожнього входу (REFORMS 3f / 4b): порожній текст -> нульовий вектор,
порожній / закороткий ряд -> NaN-вектор (далі імпутер), лічильники n_empty_*.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


def _as_texts(X) -> List[str]:
    arr = np.asarray(X, dtype=object).reshape(-1)
    return ["" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in arr]


class TextExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, max_features: int = 500, n_components: int = 5,
                 random_state: int = 42, min_df: int = 2):
        self.max_features = max_features
        self.n_components = n_components
        self.random_state = random_state
        self.min_df = min_df

    def fit(self, X, y=None):
        texts = _as_texts(X)
        self.n_empty_fit_ = sum(1 for t in texts if not t.strip())
        self.n_features_in_ = 1
        non_empty = [t for t in texts if t.strip()]
        self.vectorizer_ = TfidfVectorizer(max_features=self.max_features, stop_words="english",
                                           min_df=self.min_df)
        self.svd_ = None
        if len(non_empty) >= max(self.min_df, self.n_components + 1):
            tfidf = self.vectorizer_.fit_transform(non_empty)
            k = min(self.n_components, tfidf.shape[1] - 1)
            if k >= 1:
                self.svd_ = TruncatedSVD(n_components=k, random_state=self.random_state).fit(tfidf)
        return self

    def transform(self, X):
        check_is_fitted(self, "vectorizer_")
        texts = _as_texts(X)
        self.n_empty_transform_ = sum(1 for t in texts if not t.strip())
        out = np.zeros((len(texts), self.n_components))
        if self.svd_ is not None:
            z = self.svd_.transform(self.vectorizer_.transform(texts))  # порожній текст -> 0-вектор
            out[:, : z.shape[1]] = z
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"text_svd{i}" for i in range(self.n_components)], dtype=object)


class SignalExtractor(BaseEstimator, TransformerMixin):
    """Ознаки сигналу з кожного 1-D ряду (список масивів різної довжини).

    Короткі ряди доповнюються нулями до n_fft. Ряд коротший за min_length -> NaN.
    sr — номінальна частота дискретизації (1 відлік = 1 платіж), потрібна librosa для шкал.
    """

    def __init__(self, n_mfcc: int = 13, n_fft: int = 32, hop_length: int = 8,
                 n_mels: int = 20, sr: int = 22050, min_length: int = 3):
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.sr = sr
        self.min_length = min_length

    def fit(self, X, y=None):
        return self

    def _one(self, series) -> np.ndarray:
        import librosa

        y = np.asarray(series, dtype=float)
        y = y[np.isfinite(y)]
        if y.size < self.min_length:
            return np.full(2 + self.n_mfcc, np.nan)
        y = y - y.mean()                                    # центрування в межах ряду
        scale = np.abs(y).max()
        y = (y / scale if scale > 0 else y).astype(np.float32)
        if y.size < self.n_fft:
            y = np.pad(y, (0, self.n_fft - y.size))
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=self.n_fft,
                                                 hop_length=self.hop_length, center=False)
        cent = librosa.feature.spectral_centroid(y=y, sr=self.sr, n_fft=self.n_fft,
                                                 hop_length=self.hop_length, center=False)
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc, n_fft=self.n_fft,
                                    hop_length=self.hop_length, n_mels=self.n_mels, center=False)
        return np.concatenate([[np.nanmean(zcr)], [np.nanmean(cent) / (self.sr / 2)],
                               np.nanmean(mfcc, axis=1)])

    def transform(self, X: Sequence) -> np.ndarray:
        import warnings

        feats = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # librosa попереджає про порожні мел-фільтри
            for s in X:
                feats.append(self._one(s))
        out = np.vstack(feats) if feats else np.empty((0, 2 + self.n_mfcc))
        self.n_empty_ = int(np.isnan(out[:, 0]).sum())
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(["signal_zcr", "signal_centroid"]
                          + [f"signal_mfcc{i}" for i in range(self.n_mfcc)], dtype=object)
