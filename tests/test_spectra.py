
from kea.statistics.spectra import *

import numpy as np

import pytest


####################################################################
# Make sure that we can actually generate 1,2,3 dimensional shapes #
####################################################################
def test_fft_shape_1d():
    N, D = 16, 1
    FIELD_SHAPE = (N,)*D
    kvec, fek = fourier_modal_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_xfft_shape_1d():
    N, D = 16, 1
    FIELD_SHAPE = (N,)*D
    kvec, fek = fourier_modal_spectrum(np.ones(FIELD_SHAPE), field_b=np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_fft_shape_2d():
    N, D = 16, 2
    FIELD_SHAPE = (N,)*D
    kvec, fek = fourier_modal_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_fft_shape_3d():
    N, D = 16, 3
    FIELD_SHAPE = (N,)*D
    kvec, fek = fourier_modal_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_bt_shape_1d():
    N, D = 16, 1
    FIELD_SHAPE = (N,)*D
    kvec, fek = bt_modal_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_bt_shape_2d():
    N, D = 16, 2
    FIELD_SHAPE = (N,)*D
    kvec, fek = bt_modal_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_bt_shape_3d():
    N, D = 16, 3
    FIELD_SHAPE = (N,)*D
    kvec, fek = bt_modal_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (D, N), 'Wavenumbers not expected shape'
    assert np.shape(fek) == FIELD_SHAPE, 'Modal spectrum not expected shape'

def test_dog_shape_1d():
    N, D = 16, 1
    FIELD_SHAPE = (N,)*D
    kvec, fek = dog_averaged_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (N//2-1,), 'Wavenumbers not expected shape'
    assert np.shape(fek) == (N//2-1,), 'Spectrum not expected shape'

def test_xdog_shape_1d():
    N, D = 16, 1
    FIELD_SHAPE = (N,)*D
    kvec, fek = dog_averaged_spectrum(np.ones(FIELD_SHAPE), field_b=np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (N//2-1,), 'Wavenumbers not expected shape'
    assert np.shape(fek) == (N//2-1,), 'Spectrum not expected shape'

def test_dog_shape_2d():
    N, D = 16, 2
    FIELD_SHAPE = (N,)*D
    kvec, fek = dog_averaged_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (N//2-1,), 'Wavenumbers not expected shape'
    assert np.shape(fek) == (N//2-1,), 'Spectrum not expected shape'

def test_dog_shape_3d():
    N, D = 16, 3
    FIELD_SHAPE = (N,)*D
    kvec, fek = dog_averaged_spectrum(np.ones(FIELD_SHAPE))
    assert np.shape(kvec) == (N//2-1,), 'Wavenumbers not expected shape'
    assert np.shape(fek) == (N//2-1,), 'Spectrum not expected shape'

#######################################################
# Test spectral densities provide appropriate results #
#######################################################
def test_fft_noise():
    field = np.random.normal(0., 1., (256,))
    kvec, fek = fourier_modal_spectrum(field)
    assert np.isclose(np.nanmean(fek), np.nanmean(np.abs(field)**2)*(1./256.)), 'Not expected spectra'

def test_fft_sine():
    x = np.linspace(0., 100., 1000)*(2.*np.pi/100.)
    field = np.sin(100.*x)
    kvec, fek = fourier_modal_spectrum(field)
    assert np.argmax(fek[500:]) == 100., 'Not expected spectra'

def test_cross_spectrum_consistency():
    SCALES = np.array([1.5, 2.5, 4.0])
    a, b = np.random.normal(0., 1., size=(32,32)), np.random.normal(0., 1., size=(32,32))
    _, auto = dog_averaged_spectrum(a, discrete_scales=SCALES)
    _, cross_aa = dog_averaged_spectrum(a, field_b=a, discrete_scales=SCALES)
    _, ab = dog_averaged_spectrum(a, field_b=b, discrete_scales=SCALES)
    _, ba = dog_averaged_spectrum(b, field_b=a, discrete_scales=SCALES)
    np.testing.assert_allclose(cross_aa, auto, rtol=1e-12)
    np.testing.assert_allclose(ab, ba, rtol=1e-10)

def test_cross_spectrum_with_self_equals_auto():
    shape, dims = (32, 32), (3.0, 3.0)
    f = np.random.normal(size=shape)
    _, Ea = fourier_modal_spectrum(f, phys_dims=dims)
    _, Ex = fourier_modal_spectrum(f, f, phys_dims=dims)
    assert np.allclose(Ea, Ex)
 
def test_cross_spectrum_symmetric_in_arguments():
    shape, dims = (32, 32), (3.0, 3.0)
    a, b = np.random.normal(size=shape), np.random.normal(size=shape)
    _, E_ab = fourier_modal_spectrum(a, b, phys_dims=dims)
    _, E_ba = fourier_modal_spectrum(b, a, phys_dims=dims)
    assert np.allclose(E_ab, E_ba)          # real part only is returned
 
def test_cross_spectrum_is_real_and_sums_to_covariance():
    shape, dims = (32, 32), (3.0, 3.0)
    a = np.random.normal(size=shape)
    b = 0.5 * a + np.random.normal(size=shape)
    _, E = fourier_modal_spectrum(a, b, phys_dims=dims)
    assert np.isrealobj(E)
    assert np.isclose(E.sum() * np.prod([2 * np.pi / L for L in dims]), np.mean(a * b), rtol=1e-10)

def test_cross_spectrum_of_uncorrelated_orthogonal_modes_is_zero():
    N, L = 64, 10.0
    x = np.arange(N) * L / N
    a = np.cos(2 * np.pi * 2 * x / L)
    b = np.cos(2 * np.pi * 5 * x / L)
    _, E = fourier_modal_spectrum(a, b, phys_dims=(L,))
    assert np.allclose(E, 0, atol=1e-12)
 
def test_cross_spectrum_negative_for_anticorrelated():
    shape, dims = (32,), (4.0,)
    a = np.random.normal(size=shape)
    _, E = fourier_modal_spectrum(a, -a, phys_dims=dims)
    assert np.all(E <= 1e-15)
    _, Ea = fourier_modal_spectrum(a, phys_dims=dims)
    assert np.allclose(E, -Ea)

#######################################################
# Test for bugfixes                                   #
#######################################################
def test_exposure_bugfix():
    N = 256
    D = 1
    field = np.ones((N,)*D)
    exposure = np.ones_like(field)
    kvec, fek = dog_averaged_spectrum(field, exposure)
    assert np.shape(kvec) == (N//2-1,), 'Wavenumbers not expected shape'
    assert np.shape(fek) == (N//2-1,), 'Spectrum not expected shape'

