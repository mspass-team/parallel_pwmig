"""Regression for depths in the native layered velocity model."""

import pytest

from pwmigpy.ccore.seispp import DoubleVector, VelocityModel_1d


def test_layer_boundary_and_deepest_gradient():
    model = VelocityModel_1d()
    model.nlayers = 3
    model.z = DoubleVector([0.0, 410.0, 660.0])
    model.v = DoubleVector([8.0, 9.0, 10.0])
    model.grad = DoubleVector([0.001, 0.002, 0.003])

    assert model.getv(-1.0) == 8.0
    assert model.getv(409.0) == pytest.approx(8.409)
    assert model.getv(410.0) == 9.0
    assert model.getv(659.0) == pytest.approx(9.498)
    assert model.getv(660.0) == 10.0
    assert model.getv(700.0) == pytest.approx(10.12)
