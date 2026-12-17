import numpy as np
import pandas as pd
from factor import baseline
from evaluation import daily


def fixture():
    j = np.arange(280, dtype=float)[:, None]
    k = np.arange(12, dtype=float)[None, :]

    def frame(a):
        return pd.DataFrame(a, index=pd.bdate_range("2020-01-01", periods=280))

    c = frame(10 + j * (1 + k / 10) + k)
    o = c.shift() * (1 + frame(np.sin(j + k) / 20))
    return dict(
        close=c,
        open=o,
        prev=c.shift(),
        turnover=frame((j + 3 * k) % 17 + 1),
        member=c.notna(),
    )


def test_definition():
    d = fixture()
    c, o, t = d["close"], d["open"], d["turnover"]
    s = baseline(d)
    g = o / c.shift() - 1
    expected = np.mean([abs(row[0] - np.mean(row)) for row in g.to_numpy()[-20:]])
    np.testing.assert_allclose(s.iloc[-1, 0], -expected, atol=1e-12)
    assert s.iloc[:20].isna().all().all()


def test_forward_label_and_boundary():
    d = fixture()
    score = d["close"]
    days = score.index
    z = daily(score, d, days[10], days[19])
    assert z.gross.iloc[-2:].isna().all()
    expected = d["open"].iloc[12, -1] / d["open"].iloc[11, -1] - 1
    np.testing.assert_allclose(z.gross.iloc[0], expected)
    np.testing.assert_allclose(z.net.iloc[0], expected - 0.0025)
    assert z.turnover.iloc[1] == 0
