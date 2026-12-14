"""
Escalation Specialist Agent Module.
Handles query transfers to human support representatives for low-confidence queries,
explicit human handoff requests, or sensitive customer scenarios.
"""

import random
from typing import Dict, Any, Optional
from utils.logging_utils import get_logger
from utils.tenant_db import create_ticket

logger = get_logger("EscalationAgent")

HUMAN_REQUEST_KEYWORDS = [
    "human", "agent", "representative", "real person", "person",
    "customer support executive", "customer service officer",
    "talk to someone", "speak to someone", "connect me", "escalate",
    "contact support", "contact customer support", "email support",
    "manager", "speak with a manager", "talk to a manager",
]

SENSITIVE_KEYWORDS = [
    "hacked", "stolen", "unauthorized", "fraud", "scam",
    "double charged", "legal action", "lawyer", "police", "court",
    "dispute", "complaint", "file a complaint", "chargeback",
]


class EscalationAgent:
    """
    Specialist Agent responsible for managing human support handoffs and risk escalation.
    """

    def generate_ticket_id(self) -> str:
        """Generates a tracking ticket ID for human support queues."""
        random_num = random.randint(1000, 9999)
        return f"TICKET-{random_num}"

    def check_explicit_human_request(self, query: str) -> bool:
        """Checks if the query contains explicit requests for a human agent."""
        query_lower = query.lower()
        return any(kw in query_lower for kw in HUMAN_REQUEST_KEYWORDS)

    def check_sensitive_topic(self, query: str) -> bool:
        """Checks if the query involves sensitive security or legal topics."""
        query_lower = query.lower()
        return any(kw in query_lower for kw in SENSITIVE_KEYWORDS)

    def process(
        self,
        query: str,
        reason: Optional[str] = None,
        confidence: float = 0.0,
        company: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Processes an escalation trigger and constructs a human transfer response payload.

        Args:
            query: User customer support query.
            reason: Optional explicit reason for escalation.
            confidence: Confidence score of preceding agent attempt.

        Returns:
            Dict containing agent name, answer message, confidence, escalation status, and ticket ID.
        """
        logger.info(f"Processing Escalation Agent request for query: '{query}'")
        ticket_id = self.generate_ticket_id()

        # Determine escalation reason
        is_explicit_request = self.check_explicit_human_request(query)
        is_sensitive = self.check_sensitive_topic(query)
        if is_explicit_request:
            determined_reason = "Explicit human support representative requested"
        elif is_sensitive:
            determined_reason = "Sensitive / high-priority issue detected"
        elif reason:
            determined_reason = reason
        else:
            determined_reason = "Low retrieval confidence / Outside knowledge base"

        logger.info(f"Escalation Triggered: Reason='{determined_reason}' | Ticket={ticket_id}")
        tenant = company or {"slug": "default", "name": "Default Company", "support_email": "support@example.com"}
        company_name = tenant.get("name", "the support")
        support_email = tenant.get("support_email", "")
        subject = f"Support request {ticket_id}: {query[:70]}"
        recent_messages = [str(message).strip() for message in tenant.get("recent_user_messages", []) if str(message).strip()]
        recent_messages = recent_messages[-5:]
        recent_summary = "\n".join(f"- {message[:200]}" for message in recent_messages)
        recent_context = f"\n\nRecent chat context:\n{recent_summary}" if recent_summary else ""
        body = (
            f"Hello {company_name} Support,\n\nA customer needs help with:\n{query}"
            f"{recent_context}\n\nReason: {determined_reason}\nTicket ID: {ticket_id}"
            "\n\nPlease follow up with the customer."
        )
        if company and company.get("ticket_source") == "user_chat":
            create_ticket(
                ticket_id,
                tenant.get("slug", ""),
                query,
                determined_reason,
                subject,
                body,
                source="user_chat",
            )

        if is_explicit_request:
            destination = f" at {support_email}" if support_email else ""
            answer_message = (
                f"Absolutely — I'm connecting you with the {company_name} support team. "
                f"Your ticket ID is {ticket_id}; the team can be reached{destination}. "
                "Please review or edit the pre-filled email draft below and send it with any extra details."
            )
        elif is_sensitive:
            destination = f" at {support_email}" if support_email else ""
            answer_message = (
                f"I'm sorry you're dealing with this. I've created priority ticket {ticket_id} "
                f"for the {company_name} support team{destination}. Please review or edit the pre-filled "
                "email draft below and send it so the team has the full context."
            )
        else:
            destination = f" to {support_email}" if support_email else " to the support team"
            answer_message = (
                f"I couldn't find a reliable answer in the uploaded FAQ and policy documents. "
                f"I've created ticket {ticket_id}. Please review or edit the pre-filled email draft below "
                f"and send it{destination} so they can help."
            )

        return {
            "agent": "escalation",
            "answer": answer_message,
            "confidence": round(float(confidence), 4),
            "escalated": True,
            "reason": determined_reason,
            "ticket_id": ticket_id,
            "email_draft": {"to": tenant.get("support_email", ""), "subject": subject, "body": body},
        }


# Global Singleton Escalation Agent Instance
escalation_agent = EscalationAgent()


def process_escalation_query(
    query: str,
    reason: Optional[str] = None,
    confidence: float = 0.0,
    company: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Helper function interface for processing escalation requests."""
    return escalation_agent.process(query=query, reason=reason, confidence=confidence, company=company)


def process_escalation(
    query: str,
    reason: Optional[str] = None,
    confidence: float = 0.0,
    company: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Public helper matching the Phase 6 escalation agent interface."""
    return escalation_agent.process(query=query, reason=reason, confidence=confidence, company=company)
