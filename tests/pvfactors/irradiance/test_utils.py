import math
import numpy as np
import pytest
from  xm_solarlib.pvfactors.irradiance.utils import \
    perez_diffuse_luminance, breakup_df_inputs, \
    calculate_circumsolar_shading, calculate_horizon_band_shading, \
    gaussian, gaussian_shading, integral_default_gaussian, \
    uniform_circumsolar_disk_shading


def test_calculate_circumsolar_shading():
    """
    Test that the disk shading function stays consistent
    """
    # Test for one value of 20% of the diameter being covered
    percentage_distance_covered = 20.
    percent_shading = calculate_circumsolar_shading(
        percentage_distance_covered, model='uniform_disk')

    # Compare to expected
    expected_disk_shading_perc = 14.2378489933
    atol = 0
    rtol = 1e-8
    np.testing.assert_allclose(expected_disk_shading_perc, percent_shading,
                               atol=atol, rtol=rtol)

    assert calculate_circumsolar_shading(20., model='gaussian') == \
        gaussian_shading(20.)


def test_calculate_circumsolar_shading_invalid_model():
    with pytest.raises(ValueError, match='model does not exist'):
        calculate_circumsolar_shading(20., model='invalid')


def test_gaussian_helpers():
    assert integral_default_gaussian(0., 1.) == .5 * math.erf(1.)
    assert np.isclose(gaussian(0.), 1. / np.sqrt(2. * np.pi))


def test_gaussian_shading_boundaries():
    assert gaussian_shading(-1.) == 0.
    assert gaussian_shading(101.) == 100.
    assert 0. < gaussian_shading(50.) < 100.


def test_uniform_circumsolar_disk_shading_boundaries():
    assert uniform_circumsolar_disk_shading(0.) == 0.
    assert uniform_circumsolar_disk_shading(25.) > 0.
    assert uniform_circumsolar_disk_shading(75.) < 100.
    assert uniform_circumsolar_disk_shading(100.) == 100.


def test_calculate_horizon_band_shading():
    """Test that calculation of horizon band shading percentage is correct """

    shading_angle = np.array([-10., 0., 3., 9., 20.])
    horizon_band_angle = 15.
    percent_shading = calculate_horizon_band_shading(shading_angle,
                                                     horizon_band_angle)
    expected_percent_shading = [0., 0., 20., 60., 100.]
    np.testing.assert_allclose(expected_percent_shading, percent_shading)