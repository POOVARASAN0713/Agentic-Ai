"""
Unit Tests for Escalation Specialist Agent.
Tests explicit human request triggers, sensitive scenario escalation, low confidence fallback, and ticket creation.
"""

import pytest
from agents.escalation_agent import escalation_agent, process_escalation_query


def test_explicit_human_request():
    """Test escalation when user explicitly requests a human representative."""
    query = "Please connect me to a human representative right now."
    response = process_escalation_query(query)

    assert response["agent"] == "escalation"
    assert response["escalated"] is True
    assert "Explicit human support representative requested" in response["reason"]
    assert response["ticket_id"].startswith("TICKET-")
    assert "ticket ID is" in response["answer"]
    assert "confident" not in response["answer"].lower()


def test_sensitive_scenario_escalation():
    """Test escalation when sensitive security keywords are detected."""
    query = "My account was hacked and there is an unauthorized charge."
    response = process_escalation_query(query)

    assert response["agent"] == "escalation"
    assert response["escalated"] is True
    assert "Sensitive / high-priority issue detected" in response["reason"]
    assert response["ticket_id"] is not None


def test_low_confidence_fallback_escalation():
    """Test escalation when triggered by preceding agent low confidence."""
    query = "What is the policy for deep space exploration?"
    response = process_escalation_query(query, reason="Low retrieval confidence", confidence=0.25)

    assert response["agent"] == "escalation"
    assert response["escalated"] is True
    assert response["confidence"] == 0.25
    assert response["reason"] == "Low retrieval confidence"
    assert "uploaded FAQ and policy documents" in response["answer"]


@pytest.mark.parametrize(
    "query",
    [
        "Please connect me to a human.",
        "I would like to speak with a manager.",
        "Please connect me to an agent.",
    ],
)
def test_explicit_handoff_is_confident_and_points_to_company_email(query):
    response = process_escalation_query(
        query,
        company={
            "name": "Kaveri Care",
            "support_email": "care@example.com",
            "recent_user_messages": ["My appointment was rescheduled twice."],
        },
    )

    assert response["agent"] == "escalation"
    assert "connecting you" in response["answer"].lower()
    assert response["ticket_id"] in response["answer"]
    assert "care@example.com" in response["answer"]
    assert "confident" not in response["answer"].lower()
    assert "not found" not in response["answer"].lower()
    assert "appointment was rescheduled twice" in response["email_draft"]["body"]


def test_complaint_escalation_is_empathetic_and_marks_priority():
    response = process_escalation_query(
        "I want to file a complaint about this billing dispute.",
        company={"name": "Kaveri Care", "support_email": "care@example.com"},
    )

    assert "sorry" in response["answer"].lower()
    assert "priority ticket" in response["answer"].lower()
    assert response["ticket_id"] in response["answer"]
    assert "pre-filled email draft" in response["answer"]
