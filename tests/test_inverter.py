import numpy as np
import pandas as pd
from .conftest import assert_series_equal, DATA_DIR
from numpy.testing import assert_allclose
from xm_solarlib import inverter
import pytest

def test_sandia_multi():
    cec_inverter_parameters = {
        'Name': 'Inversor Test',
        'Vac': 208.0,
        'Paco': 250.0,
        'Pdco': 250.0,
        'Vdco': 30.0,
        'Pso': 1.0,
        'C0': -5.0e-05,
        'C1': -6.0e-04,
        'C2': 0.08,
        'C3': -0.1,
        'Pnt': 0.02,
        'Vdcmax': 48.0,
        'Idcmax': 9.8,
        'Mppt_low': 27.0,
        'Mppt_high': 39.0,
    }
    
    vdcs = pd.Series(np.linspace(0, 50, 3))
    idcs = pd.Series(np.linspace(0, 11, 3)) / 2
    pdcs = idcs * vdcs
    pacs = inverter.sandia_multi((vdcs, vdcs), (pdcs, pdcs), cec_inverter_parameters)
    assert_series_equal(pacs, pd.Series([-0.020000, 137.98070362944736, 250.000000]))
    # with lists instead of tuples
    pacs = inverter.sandia_multi([vdcs, vdcs], [pdcs, pdcs], cec_inverter_parameters)
    assert_series_equal(pacs, pd.Series([-0.020000, 137.98070362944736, 250.000000]))
    # with arrays instead of tuples
    pacs = inverter.sandia_multi(np.array([vdcs, vdcs]), np.array([pdcs, pdcs]), cec_inverter_parameters)
    assert_allclose(pacs, np.array([-0.020000, 137.98070362944736, 250.000000]))


def test_sandia_multi_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match='different lengths'):
        inverter.sandia_multi([30.], [100., 200.], {})


@pytest.mark.parametrize('power_ac, p_dc, expected', [
    (100., 0., -2.),
    (100., 10., 100.),
    (300., 10., 250.),
])
def test_sandia_limits_scalar(power_ac, p_dc, expected):
    result = inverter._sandia_limits(
        power_ac, p_dc, paco=250., pnt=2., pso=1.)
    assert result == expected
    
INVERTER_TEST_MEAS = DATA_DIR / 'inverter_fit_snl_meas.csv'
INVERTER_TEST_SIM = DATA_DIR / 'inverter_fit_snl_sim.csv'

@pytest.mark.parametrize('infilen, expected', [
    (INVERTER_TEST_MEAS, {'Paco': 333000., 'Pdco': 343251., 'Vdco': 740., 'Pso': 1427.746, 'C0': -5.768e-08, 'C1': 3.596e-05,
                          'C2': 1.038e-03, 'C3': 2.978e-05, 'Pnt': 1.}),
    (INVERTER_TEST_SIM,  {'Paco': 1000., 'Pdco': 1050., 'Vdco': 240., 'Pso': 10., 'C0': 1e-6, 'C1': 1e-4, 'C2': 1e-2,
                          'C3': 1e-3, 'Pnt': 1.}),
])
def test_fit_sandia(infilen, expected):
    curves = pd.read_csv(infilen)
    dc_power = curves['ac_power'] / curves['efficiency']
    result = inverter.fit_sandia(ac_power=curves['ac_power'],
                                 dc_power=dc_power,
                                 dc_voltage=curves['dc_voltage'],
                                 dc_voltage_level=curves['dc_voltage_level'],
                                 p_ac_0=expected['Paco'], p_nt=expected['Pnt'])
    print('')
    print(f'========= test_fit_sandia. Archivo: {infilen}. result: =========')
    print(result)
    print('==============================================')
    assert expected == pytest.approx(result, rel=1e-3)
