"""Thin Mode A handler for synthetic gateway route admission."""

from utm_lab.catalog.loader import load_catalog
from utm_lab.contracts.diagnostics import CheckEvidence
from utm_lab.contracts.units import GATEWAY_EXPERIMENT_ID
from utm_lab.estimates.gateway_route_admission import (
    _DENIED,
    _NONE,
    _ROUTED,
    GatewayRouteResult,
    admit_route,
    estimate_gateway_route,
)
from utm_lab.execution.ports import ExecutionContext, HandlerResult

_REQUIRED_OUTPUTS = ("decision", "eligible_count")
_SUMMARY = (
    "caller scope, tenant route filters, least-load selection, "
    "and the selected identifier hold"
)
_FAIL = "the gateway route decision failed validation"
_DECISION_CODES = {_ROUTED: 1, _DENIED: 2, _NONE: 3}
_ENDPOINT_CODES = {"a-blue": 1, "a-green": 2, "a-v2": 3, "b-low": 4}


class GatewayRouteHandler:
    """Admit one synthetic route and check the scope and selection evidence."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, context: ExecutionContext) -> HandlerResult:
        self.calls += 1
        if context.cancellation_requested() or context.deadline_expired():
            return HandlerResult()
        estimate = estimate_gateway_route(context.resolved_request.parameters)
        return HandlerResult(outputs=estimate.outputs, checks=_passed_checks(estimate))


def _passed_checks(estimate: GatewayRouteResult) -> tuple[CheckEvidence, ...]:
    complete = _properties_hold(estimate)
    evidence: list[CheckEvidence] = []
    for experiment in load_catalog().discover():
        if experiment.experiment_id != GATEWAY_EXPERIMENT_ID:
            continue
        for declared in experiment.relevant_checks:
            if declared.scope != "per_run" or not declared.mandatory:
                continue
            evidence.append(
                CheckEvidence(
                    check_id=declared.check_id,
                    revision=declared.revision,
                    scope=declared.scope,
                    status="pass" if complete else "fail",
                    mandatory=True,
                    expected_summary=_SUMMARY,
                    actual_summary=_SUMMARY if complete else _FAIL,
                    evidence_reference=estimate.selected_id,
                    reason=None if complete else _FAIL,
                )
            )
    return tuple(evidence)


def _properties_hold(estimate: GatewayRouteResult) -> bool:
    present = {output.output_id for output in estimate.outputs}
    if any(output_id not in present for output_id in _REQUIRED_OUTPUTS):
        return False
    if estimate.caller_scope != estimate.tenant_id:
        if estimate.decision != _DENIED or estimate.eligible_count != 0 or estimate.selected_id is not None:
            return False
    else:
        eligible, selected = admit_route(
            estimate.tenant_id,
            estimate.route_name,
            estimate.model_version,
        )
        if selected is None:
            if estimate.decision != _NONE or estimate.eligible_count != 0 or estimate.selected_id is not None:
                return False
        elif (
            estimate.decision != _ROUTED
            or estimate.eligible_count != len(eligible)
            or estimate.selected_id != selected.endpoint_id
            or any(endpoint.load < selected.load for endpoint in eligible)
        ):
            return False
    return _outputs_match(estimate)


def _outputs_match(estimate: GatewayRouteResult) -> bool:
    outputs = {item.output_id: item for item in estimate.outputs}
    if not _count(outputs["decision"].scalar, _DECISION_CODES[estimate.decision]):
        return False
    if not _count(outputs["eligible_count"].scalar, estimate.eligible_count):
        return False
    selected = outputs.get("selected_endpoint")
    if estimate.selected_id is None:
        return selected is None
    if selected is None or estimate.selected_id not in _ENDPOINT_CODES:
        return False
    return _count(selected.scalar, _ENDPOINT_CODES[estimate.selected_id])


def _count(cell: object, value: int) -> bool:
    return cell is not None and cell.state == "finite" and cell.value == value
