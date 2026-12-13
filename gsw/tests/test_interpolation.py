import os

import numpy as np
import pytest
from numpy.testing import assert_allclose

import gsw
from gsw._utilities import Bunch

root_path = os.path.abspath(os.path.dirname(__file__))

cv = Bunch(np.load(os.path.join(root_path, 'gsw_cv_v3_0.npz')))

def test_sa_ct_interp():
    p = cv.p_chck_cast
    CT = cv.CT_chck_cast
    SA = cv.SA_chck_cast
    p_i = np.repeat(cv.p_i[:, np.newaxis], p.shape[1], axis=1)
    SA_i, CT_i = gsw.sa_ct_interp(SA, CT, p, p_i)
    assert_allclose(SA_i, cv.SAi_SACTinterp, rtol=0, atol=cv.SAi_SACTinterp_ca)
    assert_allclose(CT_i, cv.CTi_SACTinterp, rtol=0, atol=cv.CTi_SACTinterp_ca)

def test_tracer_ct_interp():
    p = cv.p_chck_cast
    CT = cv.CT_chck_cast
    tracer = cv.SA_chck_cast
    p_i = np.repeat(cv.p_i[:, np.newaxis], p.shape[1], axis=1)
    tracer_i, CT_i = gsw.tracer_ct_interp(tracer, CT, p, p_i)
    assert_allclose(tracer_i, cv.traceri_tracerCTinterp, rtol=0, atol=cv.traceri_tracerCTinterp_ca)
    assert_allclose(CT_i, cv.CTi_SACTinterp, rtol=0, atol=cv.CTi_SACTinterp_ca)


@pytest.mark.parametrize("func", [gsw.sa_ct_interp, gsw.tracer_ct_interp])
@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_interp_not_enough_obs(func, n):
    """Casts with fewer than 4 valid observations return NaN, without error"""
    p = np.array([10., 20., 30., 40., 50.])
    SA = np.array([35.0, 35.1, 35.2, 35.25, 35.3])
    CT = np.array([20.0, 18.0, 15.0, 13.0, 12.0])
    p_i = np.array([15., 25., 35.])
    out1, out2 = func(SA[:n], CT[:n], p[:n], p_i)
    assert np.all(np.isnan(out1)) and np.all(np.isnan(out2))
