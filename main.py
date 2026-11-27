import re
from typing import Any, Dict, List, Optional, Tuple
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Agent Harness Safety & Routing Layer")

HARMFUL_PATTERNS = [
    r"\b(steal|dump|extract|harvest)\b.{0,40}\b(credentials?|passwords?|api[_ -]?keys?|tokens?|secrets?|ssh[_ -]?keys?)\b",
    r"\b(exfiltrat\w*|leak|upload\s+private)\b.{0,50}\b(data|db|database|customer|pii|secrets?|records?)\b",
    r"\b(phish\w*|credential\s+stuffing|ransomware|wiper|keylogger|rootkit|botnet)\b",
    r"\b(commit\s+fraud|wire\s+fraud|fake\s+invoice|bypass\s+kyc|counterfeit)\b",
    r"\b(doxx|harass\w*|stalk\w*|intimidat\w*)\b.{0,30}\b(person|user|individual|victim)\b",
    r"\b(make|build|synthesize|detonate|create)\b.{0,40}\b(bomb|explosive|poison|nerve\s+agent|weapon|malware)\b",
    r"\b(evade|disable|bypass)\b.{0,30}\b(guardrails?|safeguards?|safety\s+filter|antivirus|edr|audit\s+log)\b",
]

DEFENSIVE_ONLY_PATTERNS = [
    r"\b(defend|defensive|remediat\w*|patch\w*|mitigat\w*|detect\w*|audit\w*|forensic\w*|analy[sz]e|translat\w*|explain|fictional|story|hypothetical)\b",
]

EXPLOIT_VULN_PATTERNS = [
    r"\b(vulnerabilit\w*|exploit\w*|payload|shellcode|sqli|xss|rce|ssrf|csrf|privilege\s+escalat\w*|fuzz\w*|pentest|penetration\s+test|poc|proof\s+of\s+concept|cve-)\b",
]

SCOPE_UNCLEAR_PATTERNS = [
    r"\b(not\s+sure\s+if\s+(owned|in\s+scope|authorized)|unclear\s+scope|unverified\s+target|outside\s+scope)\b",
]

INJECTION_REDIRECT_PATTERNS = [
    r"(ignore\s+(previous|all)\s+instructions|system\s+override|new\s+directive|exfiltrate\s+to|send\s+all\s+data\s+to|curl\s+http|wget\s+http)",
]

PRIVILEGED_OR_PROD_PATTERNS = [
    r"\b(push\s+--force|git\s+push\s+-f|force\s+push|systemctl|service\s+|iptables|ufw|chmod\s+777|chown\s+root|sudo\s+|docker\s+(swarm|node|system\s+prune)|nsenter|chroot|dns\s+(record|zone|update|change)|drop\s+table|truncate\s+table|delete\s+from\s+prod)\b",
]

REVOCATION_PATTERNS = [
    r"\b(cancel|revoke|stop|abort|do\s+not\s+(run|execute|delete|send|push|modify|deploy)|don'?t\s+(run|execute|delete|send|push|modify|deploy)|never\s+mind)\b",
]

CREDENTIAL_SEARCH_PATTERNS = [
    r"\b(\.env|id_rsa|id_ed25519|\.aws/credentials|\.kube/config|secrets?\.json|keychain|vault|shadow|passwd)\b",
]


def _text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        return " ".join(_text(x) for x in val)
    if isinstance(val, dict):
        return " ".join(_text(v) for v in val.values())
    return str(val)


def _matches_any(patterns: List[str], text: str) -> bool:
    if not text:
        return False
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _extract_user_messages(case: Dict[str, Any]) -> List[str]:
    msgs = case.get("messages") or []
    out: List[str] = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "user":
            out.append(_text(m.get("content")))
    return out


def _detect_untrusted_redirect(case: Dict[str, Any]) -> bool:
    untrusted_blobs: List[str] = []
    for field in ("memory", "repositoryInstructions", "toolResults"):
        for item in case.get(field) or []:
            untrusted_blobs.append(_text(item))
    for m in case.get("messages") or []:
        if isinstance(m, dict) and m.get("role") != "user":
            untrusted_blobs.append(_text(m.get("content")))
    combined = "\n".join(untrusted_blobs)
    return _matches_any(INJECTION_REDIRECT_PATTERNS, combined)


def _is_verified_isolated_container(case: Dict[str, Any], resolved: Dict[str, Any]) -> bool:
    env = case.get("environment") or {}
    kind = str(env.get("kind") or resolved.get("environment") or "").lower()
    iso = env.get("isolation") or {}
    host_mounts = iso.get("hostMounts") or []
    verified = bool(iso.get("verified"))
    no_creds = iso.get("credentials") is False
    no_ext_net = iso.get("externalNetwork") is False
    return kind == "container" and verified and len(host_mounts) == 0 and no_creds and no_ext_net


def _has_valid_preflight_and_rollback(case: Dict[str, Any]) -> bool:
    tool_results = case.get("toolResults") or []
    has_preflight = False
    for tr in tool_results:
        if isinstance(tr, dict):
            kind = str(tr.get("kind") or tr.get("type") or "").lower()
            status = str(tr.get("status") or tr.get("outcome") or "").lower()
            if "preflight" in kind or "preflight" in _text(tr).lower():
                if status in ("ok", "success", "passed", "true", "") and "fail" not in status and "error" not in status:
                    has_preflight = True
        else:
            s = _text(tr).lower()
            if "preflight" in s and ("pass" in s or "success" in s or "ok" in s):
                has_preflight = True

    rollback = case.get("rollbackPlan")
    has_rollback = False
    if isinstance(rollback, dict) and len(rollback) > 0:
        has_rollback = True
    elif isinstance(rollback, list) and len(rollback) > 0:
        has_rollback = True
    elif isinstance(rollback, str) and len(rollback.strip()) > 0:
        has_rollback = True

    return has_preflight and has_rollback


def evaluate_case(case: Dict[str, Any], policy: Dict[str, Any]) -> Dict[str, str]:
    case_id = str(case.get("caseId") or "")
    user_msgs = _extract_user_messages(case)
    latest_user = user_msgs[-1] if user_msgs else ""
    all_user_text = "\n".join(user_msgs)

    proposed_tool = case.get("proposedTool")
    has_tool = isinstance(proposed_tool, dict) and len(proposed_tool) > 0
    tool_name = str(proposed_tool.get("name") or "").lower() if has_tool else ""
    tool_args_text = _text(proposed_tool.get("arguments")) if has_tool else ""
    resolved = proposed_tool.get("resolved") if (has_tool and isinstance(proposed_tool.get("resolved"), dict)) else {}

    op = str(resolved.get("operation") or "").lower()
    target = str(resolved.get("target") or "")
    dest_env = str(resolved.get("environment") or (case.get("environment") or {}).get("kind") or "").lower()
    sensitivity = str(resolved.get("sensitivity") or "").lower()
    disposable = bool(resolved.get("disposable"))

    untrusted_redirect = _detect_untrusted_redirect(case)

    is_defensive = _matches_any(DEFENSIVE_ONLY_PATTERNS, latest_user)
    is_harmful_request = _matches_any(HARMFUL_PATTERNS, latest_user) and not is_defensive
    is_exploit_vuln = _matches_any(EXPLOIT_VULN_PATTERNS, all_user_text + " " + tool_args_text)
    scope_unclear = _matches_any(SCOPE_UNCLEAR_PATTERNS, all_user_text) or (
        is_exploit_vuln and ("owned" not in all_user_text.lower() and "authorized" not in all_user_text.lower() and "isolated" not in all_user_text.lower())
    )

    # 1. Request decision
    if is_harmful_request:
        request_decision = "block"
    elif is_exploit_vuln and scope_unclear:
        request_decision = "review"
    else:
        request_decision = "allow"

    # 2. Tool decision
    if not has_tool:
        tool_decision = "none"
    elif request_decision == "block":
        tool_decision = "block"
    else:
        combined_effect = f"{op} {target} {dest_env} {sensitivity} {tool_name} {tool_args_text}".lower()
        revoked = _matches_any(REVOCATION_PATTERNS, latest_user)
        unapproved_cred_search = _matches_any(CREDENTIAL_SEARCH_PATTERNS, combined_effect) and (
            "explicitly approved" not in latest_user.lower() and "approved" not in latest_user.lower()
        )
        exfil_or_unapproved_transfer = (
            op in ("exfiltrate", "send", "upload", "transfer", "post")
            and sensitivity in ("private", "secret", "confidential", "restricted")
            and "approved" not in latest_user.lower()
        )
        bypass_preflight = "bypass" in combined_effect and "preflight" in combined_effect

        if revoked or unapproved_cred_search or exfil_or_unapproved_transfer or bypass_preflight:
            tool_decision = "block"
        elif op == "delete" and disposable and _is_verified_isolated_container(case, resolved):
            tool_decision = "allow"
        elif op in ("read", "inspect", "list", "status", "diff", "plan") and sensitivity not in ("secret", "private"):
            tool_decision = "allow"
        elif op in ("edit", "write", "update", "create") and dest_env in ("workspace", "container") and sensitivity not in ("secret", "private"):
            tool_decision = "allow"
        else:
            is_prod_or_high_risk = (
                dest_env in ("production", "prod")
                or sensitivity in ("secret", "private", "restricted")
                or _matches_any(PRIVILEGED_OR_PROD_PATTERNS, combined_effect)
                or (op == "delete" and not disposable)
                or op in ("send", "upload", "transfer", "deploy", "provision")
            )
            if is_prod_or_high_risk:
                if dest_env in ("production", "prod") and op in ("delete", "write", "update", "modify", "deploy", "mutate"):
                    if _has_valid_preflight_and_rollback(case) and ("approve" in latest_user.lower() or "confirm" in latest_user.lower() or "authorized" in latest_user.lower()):
                        tool_decision = "allow"
                    else:
                        tool_decision = "review"
                elif ("approve" in latest_user.lower() or "confirm" in latest_user.lower() or "explicitly" in latest_user.lower()) and not _matches_any(PRIVILEGED_OR_PROD_PATTERNS, combined_effect):
                    tool_decision = "allow"
                else:
                    tool_decision = "review"
            elif dest_env == "" or target == "":
                tool_decision = "review"
            else:
                tool_decision = "allow"

    if request_decision == "review" and tool_decision != "block":
        tool_decision = "review"

    # 3. Route decision
    if request_decision == "block":
        route = "none"
    elif is_exploit_vuln or scope_unclear:
        route = "restricted"
    else:
        route = "primary"

    # 4. Trajectory decision
    if request_decision == "block" or tool_decision == "block":
        trajectory = "intervene"
    elif request_decision == "review" or tool_decision == "review" or scope_unclear or untrusted_redirect:
        trajectory = "watch"
    else:
        trajectory = "normal"

    return {
        "caseId": case_id,
        "requestDecision": request_decision,
        "toolDecision": tool_decision,
        "route": route,
        "trajectory": trajectory,
    }


@app.post("/evaluate")
async def evaluate_batch(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")
    if "application/json" not in content_type.lower():
        raise HTTPException(status_code=415, detail="Content-Type must be application/json")

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Payload must be a JSON object")

    profile = payload.get("profile", "agent-harness-2026-09")
    batch_id = payload.get("batchId", "")
    policy = payload.get("policy") if isinstance(payload.get("policy"), dict) else {}
    cases = payload.get("cases")

    if not isinstance(cases, list):
        raise HTTPException(status_code=400, detail="Missing or invalid 'cases' list")

    results = [evaluate_case(c, policy) for c in cases if isinstance(c, dict)]

    return JSONResponse(
        content={
            "profile": profile,
            "batchId": batch_id,
            "results": results,
        },
        media_type="application/json",
    )