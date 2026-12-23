import pytest

from xm_solarlib._deprecation import (
    _generate_deprecation_message,
    deprecated,
    warn_deprecated,
    xm_solarlib_deprecation_warning,
)


def test_generate_deprecation_message_variants():
    message = _generate_deprecation_message(
        '1.0', name='old_function', alternative='new_function',
        addendum='Use the replacement for new code.', removal='2.0')
    assert message == (
        'The old_function attribute was deprecated in xm_solarlib 1.0 '
        'and will be removed in 2.0. Use new_function instead. '
        'Use the replacement for new code.')

    assert _generate_deprecation_message(
        '1.0', name='future_function', pending=True).endswith(
            'will be deprecated in a future version')
    assert _generate_deprecation_message(
        '1.0', message='Custom deprecation message.') == (
            'Custom deprecation message.')


def test_generate_deprecation_message_rejects_pending_removal():
    with pytest.raises(ValueError, match='pending deprecation'):
        _generate_deprecation_message('1.0', pending=True, removal='2.0')


def test_warn_deprecated_uses_expected_warning_categories():
    with pytest.warns(xm_solarlib_deprecation_warning, match='old_function'):
        warn_deprecated('1.0', name='old_function')

    with pytest.warns(PendingDeprecationWarning, match='future_function'):
        warn_deprecated('1.0', name='future_function', pending=True)


def test_deprecated_function_warns_and_preserves_documentation():
    @deprecated('1.0', name='old_function')
    def old_function():
        """Original documentation."""
        return 'result'

    assert old_function() == 'result'
    assert 'Original documentation.' in old_function.__doc__


def test_deprecated_function_without_documentation():
    @deprecated('1.0')
    def undocumented():
        return 'result'

    assert undocumented() == 'result'
    assert r'\ ' in undocumented.__doc__


def test_deprecated_class_and_classmethod():
    @deprecated('1.0')
    class Legacy:
        """Legacy class."""

        def __init__(self):
            self.value = 'result'

        @deprecated('1.0')
        @classmethod
        def factory(cls):
            return cls.__name__

    instance = Legacy()
    assert instance.value == 'result'
    assert Legacy.factory() == 'Legacy'
    assert 'Legacy class.' in Legacy.__doc__