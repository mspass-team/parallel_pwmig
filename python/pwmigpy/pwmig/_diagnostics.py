"""Validation of native migration components before their logs are discarded."""

from mspasspy.ccore.utility import ErrorSeverity, MsPASSError


def _validate_migration_component(component, context):
    """Reject an invalid or partial native result before accumulation."""
    # Old scratch files may contain plain GCLvectorfield3d rather than the
    # derived PWMIGfielddata. Only the derived class carries diagnostics.
    elog = getattr(component, "elog", None)
    if not elog:
        return
    failures = [
        entry
        for entry in elog.get_error_log()
        if entry.badness in (ErrorSeverity.Invalid, ErrorSeverity.Fatal)
    ]
    if failures:
        severity = (
            ErrorSeverity.Fatal
            if any(entry.badness == ErrorSeverity.Fatal for entry in failures)
            else ErrorSeverity.Invalid
        )
        details = "\n".join(
            f"{entry.algorithm}: {entry.message.strip()}" for entry in failures[:3]
        )
        raise MsPASSError(
            f"{context} reported {len(failures)} invalid ray diagnostics:\n{details}",
            severity,
        )
