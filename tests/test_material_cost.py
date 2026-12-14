import pytest
from src.estimation.labour import labour_cost
from src.estimation.paint import paint_cost
from src.estimation.primer import primer_cost
from src.estimation.putty import putty_cost


def test_paint_cost():
    quantity, cost = paint_cost(100, 2, 10, 30, 5)
    assert quantity == pytest.approx(21.0)
    assert cost == pytest.approx(630.0)


def test_primer_cost():
    quantity, cost = primer_cost(100, 1, 10, 20, 5)
    assert quantity == pytest.approx(10.5)
    assert cost == pytest.approx(210.0)


def test_putty_cost():
    quantity, cost = putty_cost(100, 1, 4, 25, 5)
    assert quantity == pytest.approx(26.25)
    assert cost == pytest.approx(656.25)


def test_labour_cost():
    assert labour_cost(100, 20) == pytest.approx(2000.0)


@pytest.mark.parametrize(
    "function,args",
    [
        (paint_cost, (0, 2, 10, 30)),
        (primer_cost, (0, 1, 10, 20)),
        (putty_cost, (0, 1, 4, 25)),
        (labour_cost, (0, 20)),
    ],
)
def test_estimation_rejects_zero_area(function, args):
    with pytest.raises(ValueError):
        function(*args)
