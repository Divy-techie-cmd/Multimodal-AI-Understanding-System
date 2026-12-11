from pathlib import Path
import numpy as np
import pandas as pd

TITLE = 'Multimodal Understanding'
TARGET = 'content_relevant'
IS_CLF = True
TARGET_SPEC = 0.45  # positive rate, or (min, max)
FEATURES = {'text_score': (0, 1, 1.0), 'image_score': (0, 1, 1.0), 'audio_score': (0, 1, 0.5), 'caption_length': (3, 80, 0.2)}  # name: (low, high, effect)
ENGINEERED = {'text_image_agreement': '1-abs(text_score-image_score)', 'fused_score': '(text_score+image_score+audio_score)/3'}
PATH = Path(__file__).resolve().parents[1] / "data" / "dataset.csv"


def is_whole(name, low, high):
    ints = isinstance(low, int) and isinstance(high, int)
    return ints and (high - low > 2 or name == "promo")


def generate(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df, score = pd.DataFrame(), np.zeros(n)
    for name, (low, high, effect) in FEATURES.items():
        u = rng.beta(2, 2, n)
        values = low + u * (high - low)
        whole = is_whole(name, low, high)
        df[name] = values.round() if whole else values.round(4)
        score += effect * (u - 0.5) / 0.22
    names = list(FEATURES)
    z = (df - df.mean()) / df.std()
    score += 0.5 * z[names[0]] * z[names[1]] + rng.normal(0, 1, n)
    if IS_CLF:
        df[TARGET] = (score > np.quantile(score, 1 - TARGET_SPEC)).astype(int)
    else:
        low, high = TARGET_SPEC
        scaled = (score - score.min()) / (score.max() - score.min())
        df[TARGET] = (low + scaled * (high - low)).round(2)
    PATH.parent.mkdir(exist_ok=True)
    df.to_csv(PATH, index=False)
    return PATH


if __name__ == "__main__":
    print(generate())
