"""隔夜距离 · higher scores rank first."""


def baseline(data):
    gap = data["open"] / data["prev"] - 1
    market = gap.where(data["member"]).mean(axis=1)
    return -gap.sub(market, axis=0).abs().rolling(20).mean()
