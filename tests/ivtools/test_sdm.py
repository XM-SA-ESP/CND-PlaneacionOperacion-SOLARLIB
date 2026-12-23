"""Pruebas para xm_solarlib.ivtools.sdm (estimacion de parametros CEC via PySAM)."""

import numpy as np
import pytest

from tests.conftest import requires_pysam
from xm_solarlib.ivtools.sdm import fit_cec_sam


@requires_pysam
def test_fit_cec_sam(cec_module_params):
    """fit_cec_sam debe ejecutar el SDK de SAM (PySAM.PySSC) y devolver los 6
    parametros del modelo de diodo unico dentro de rangos fisicamente validos,
    usando los parametros de modulo de referencia (Canadian_Solar_CS5P_220M)."""
    params = cec_module_params
    celltype_por_tecnologia = {
        'Multi-c-Si': 'multiSi',
    }
    celltype = celltype_por_tecnologia[params['Technology']]

    i_l_ref, i_o_ref, r_s, r_sh_ref, a_ref, adjust = fit_cec_sam(
        celltype=celltype,
        v_mp=params['V_mp_ref'],
        i_mp=params['I_mp_ref'],
        v_oc=params['V_oc_ref'],
        i_sc=params['I_sc_ref'],
        alpha_sc=params['alpha_sc'],
        beta_voc=params['beta_oc'],
        gamma_pmp=params['gamma_r'],
        cells_in_series=params['N_s'],
    )

    # i_l_ref debe ser cercano a i_sc (misma magnitud fisica)
    np.testing.assert_allclose(i_l_ref, params['I_sc_ref'], rtol=0.05)
    assert 0 < i_o_ref < 1e-6
    assert r_s > 0
    assert r_sh_ref > 0
    assert a_ref > 0
    assert np.isfinite(adjust)


@requires_pysam
def test_fit_cec_sam_missing_pysam_raises_import_error(monkeypatch):
    """Si PySAM no esta disponible, fit_cec_sam debe fallar con ImportError
    (y no con un traceback opaco), segun lo documentado en la funcion."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'PySAM' or name.startswith('PySAM.'):
            raise ImportError('PySAM no disponible (simulado)')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fake_import)

    with pytest.raises(ImportError):
        fit_cec_sam(
            celltype='multiSi', v_mp=8.4, i_mp=6.6, v_oc=10.4, i_sc=7.5,
            alpha_sc=0.003, beta_voc=-0.04, gamma_pmp=-0.5,
            cells_in_series=18)
