import numpy as np

from rrfit.fitfns import asymmetric_lorentzian, rr_s21_hanger
from rrfit.hangerfit import fit_s21
from rrfit.magfit import fit_magnitude


def test_fit_magnitude_recovers_frequency_and_quality_factors():
    f = np.linspace(4.995e9, 5.005e9, 1201)
    true_fr = 5.0e9
    true_phi = 0.12
    true_ql = true_fr / 2.0e6
    true_absqc = 3.3e4
    height = true_ql / true_absqc
    s21_mag = asymmetric_lorentzian(
        f,
        ofs=0.0,
        height=height,
        phi=true_phi,
        fr=true_fr,
        fwhm=true_fr / true_ql,
    )

    result = fit_magnitude(s21_mag, f)
    params = result.params.valuesdict()

    assert np.isclose(params["fr"], true_fr, rtol=1e-4)
    assert params["Ql"] > 0
    assert params["absQc"] > 0
    assert params["Qi"] > 0


def test_fit_s21_returns_expected_parameters_for_synthetic_trace():
    f = np.linspace(4.995e9, 5.005e9, 1201)
    true_params = {
        "fr": 5.0e9,
        "Ql": 2.5e4,
        "absQc": 4.0e4,
        "phi": 0.05,
    }
    s21 = rr_s21_hanger(f, **true_params)

    fit_params = fit_s21(s21.copy(), f)

    assert set(
        [
            "fr",
            "fr_err",
            "Qi",
            "Qi_err",
            "absQc",
            "absQc_err",
            "Ql",
            "Ql_err",
            "phi",
            "phi_err",
            "background_amp",
            "background_phase",
            "chisqr",
            "redchi",
        ]
    ) <= set(fit_params)
    assert np.isfinite(fit_params["fr"])
    assert fit_params["Qi"] > 0
    assert fit_params["Ql"] > 0
    assert fit_params["absQc"] > 0
    assert np.isclose(fit_params["fr"], true_params["fr"], rtol=5e-4)


def test_fit_s21_v2_magnitude_prefit_sees_db_on_deep_dip(monkeypatch):
    """The |S21| pre-fit model is in dB; feeding it log10 broke deep dips.

    Strongly overcoupled, high-|phi| resonator (like TALE04 damascene2 4p57),
    whose dip is ~35 dB deep. With log10 input the pre-fit seeded Ql ~1.5x too
    high and returned Qi ~10x too low.
    """
    import contextlib
    import io

    import rrfit.hangerfit as hangerfit
    from rrfit.dataio import Trace

    fr, absqc, phi, qi, tau = 5e9, 1.35e6, -1.02, 4.5e7, 50e-9
    ql = 1 / (1 / qi + np.cos(phi) / absqc)
    rng = np.random.default_rng(0)
    f = fr + np.linspace(-10, 10, 401) * fr / ql / 2
    s21 = rr_s21_hanger(f, fr, ql, absqc, phi, a=0.03, alpha=1.0, tau=-tau)
    s21 = s21 + 6e-5 * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    trace = Trace(
        frequency=f, s21real=s21.real, s21imag=s21.imag, tau=tau,
        power=-80.0, temperature=0.01, is_excluded=False,
    )
    trace.id = 0

    captured = {}

    def spy(s21_mag, freq, plot=False):
        captured["s21_mag"] = s21_mag
        captured["result"] = fit_magnitude(s21_mag, freq, plot=plot)
        return captured["result"]

    monkeypatch.setattr(hangerfit, "fit_magnitude", spy)
    with contextlib.redirect_stdout(io.StringIO()):
        hangerfit.fit_s21_v2(trace)

    assert np.ptp(captured["s21_mag"]) > 20  # dB, not log10
    params = captured["result"].params.valuesdict()
    assert np.isclose(params["fr"], fr, rtol=1e-6)
    assert np.isclose(params["Ql"], ql, rtol=0.1)
    assert np.isclose(params["absQc"], absqc, rtol=0.1)
    assert np.isclose(trace.Qi, qi, rtol=0.05)
