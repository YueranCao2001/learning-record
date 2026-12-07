"""Build scoped requests and check the provenance of generated citations."""

from manual_help_card_lookup import SCOPE, decision, refusal
from review_manual_qa_baseline import parse_response
from run_manual_qa_baseline import PASSAGE_FIELDS, QUESTION_FIELDS


def prepare_request(index, case, top_k, *, lt_shell_lookup=None, fault_lookup=None, safety_lookup=None):
    """Return a deterministic result or a prompt payload for an indexed edition."""
    model, edition = case.get("model"), case.get("edition")
    request = {"scope": (model, edition), "sent_ids": [], "retrieval_hits": [], "payload": None}
    if model != SCOPE["model"]:
        return {**request, **refusal("wrong_model")}
    if edition is None or (isinstance(edition, str) and not edition.strip()):
        return {**request, **refusal("missing_edition")}
    if not isinstance(edition, str) or edition not in index.resolvers:
        return {**request, **refusal("wrong_edition")}

    hits, selected = index.retrieve(case, top_k)
    sent_ids = [row["id"] for row in selected]
    result = index.resolve(case, sent_ids)
    request.update(sent_ids=sent_ids, retrieval_hits=list(hits))
    if result["route"] != "passthrough":
        return {**request, **result}
    for resolver in (lt_shell_lookup, fault_lookup, safety_lookup):
        if resolver is not None:
            lookup = resolver.resolve(case, selected)
            if lookup is not None:
                return {**request, **lookup}
    if not selected:
        return {**request, **refusal("missing_retrieved_evidence")}

    request["payload"] = {
        **{key: case[key] for key in QUESTION_FIELDS},
        "passages": [{key: row[key] for key in PASSAGE_FIELDS} for row in selected],
    }
    return {**request, **decision("model", result["reason"])}


def review_model_reply(index, request, raw, stop_reason):
    """Check answer structure and citation provenance before returning a model reply."""
    if request["route"] != "model":
        raise ValueError("The prepared request did not route to the model")
    if not isinstance(raw, str):
        return refusal("non_string_model_response")
    reply, error = parse_response(raw, stop_reason)
    if error:
        return refusal(error)
    if reply["status"] == "abstain":
        return decision("model", "model_abstention", reply)

    citations = reply["citations"]
    if not citations:
        return refusal("empty_model_citations")
    if len(set(citations)) != len(citations):
        return refusal("duplicate_model_citations")
    if any(identifier not in index.scopes_by_id for identifier in citations):
        return refusal("unknown_model_citation")
    if any(index.scopes_by_id[identifier] != request["scope"] for identifier in citations):
        return refusal("cross_edition_model_citation")
    if not set(citations).issubset(request["sent_ids"]):
        return refusal("unsent_model_citation")
    return decision("model", "model_citations_valid", reply)
