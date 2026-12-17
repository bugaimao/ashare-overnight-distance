"""隔夜距离 · higher scores rank first."""


def baseline(data):
    gap = data["open"] / data["prev"] - 1
    market = gap.where(data["member"]).mean(axis=1)
    return -gap.sub(market, axis=0).abs().rolling(20).mean()


GRID = [10, 20, 40]


def modified(data, window):
    gap = data["open"] / data["prev"] - 1
    market = gap.where(data["member"]).median(axis=1)
    distance = gap.sub(market, axis=0).abs()
    cap = distance.where(data["member"]).quantile(0.95, axis=1)
    return -distance.clip(upper=cap, axis=0).rolling(window).mean()
