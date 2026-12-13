import base64
import html
import os
import re
from email.message import EmailMessage
from html.parser import HTMLParser
from pathlib import Path


GMAIL_COMPOSE_SCOPE = "https://www.googleapis.com/auth/gmail.compose"
GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
USER_EMAIL_SCOPE = "https://www.googleapis.com/auth/userinfo.email"
OPENID_SCOPE = "openid"
EMAIL_PATTERN = re.compile(r"^[^@\s,]+@[^@\s,]+\.[^@\s,]+$")
MAX_GMAIL_SEARCH_RESULTS = 10
MAX_EMAIL_BODY_CHARS = 5000


class _HTMLTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip_depth += 1
        elif tag in ("br", "div", "p", "li") and not self.skip_depth:
            self.parts.append("\n")
        elif tag == "img" and not self.skip_depth:
            alt_text = dict(attrs).get("alt", "")
            if alt_text:
                self.parts.append(alt_text)

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip_depth:
            self.skip_depth -= 1
        elif tag in ("div", "p", "li") and not self.skip_depth:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def has_required_gmail_scopes(credentials):
    return bool(credentials) and credentials.has_scopes([
        GMAIL_COMPOSE_SCOPE,
        GMAIL_READONLY_SCOPE,
        GMAIL_SEND_SCOPE,
        USER_EMAIL_SCOPE,
    ])


def authorize_gmail():
    client_secrets = os.getenv("GOOGLE_OAUTH_CLIENT_SECRETS_FILE")
    if not client_secrets:
        raise RuntimeError(
            "Set GOOGLE_OAUTH_CLIENT_SECRETS_FILE to your Google OAuth client JSON file."
        )
    secrets_path = Path(client_secrets).expanduser()
    if not secrets_path.is_file():
        raise FileNotFoundError(
            f"Google OAuth client file was not found: {secrets_path}"
        )

    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(
        str(secrets_path),
        scopes=[
            GMAIL_COMPOSE_SCOPE,
            GMAIL_READONLY_SCOPE,
            GMAIL_SEND_SCOPE,
            USER_EMAIL_SCOPE,
            OPENID_SCOPE,
        ],
    )
    return flow.run_local_server(
        port=0, open_browser=True, prompt="consent"
    )


def gmail_profile(credentials):
    from google.auth.transport.requests import AuthorizedSession

    response = AuthorizedSession(credentials).get(
        "https://www.googleapis.com/oauth2/v2/userinfo"
    )
    response.raise_for_status()
    return response.json()["email"]


def _decode_message_part(data):
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding).decode(
        "utf-8", errors="replace"
    )


def _message_body(payload):
    plain_parts = []
    html_parts = []

    def visit(part):
        if part.get("filename"):
            return
        mime_type = part.get("mimeType", "").lower()
        data = part.get("body", {}).get("data")
        if data and mime_type == "text/plain":
            plain_parts.append(_decode_message_part(data))
        elif data and mime_type == "text/html":
            html_parts.append(_decode_message_part(data))
        for child in part.get("parts", []):
            visit(child)

    visit(payload)
    if plain_parts:
        return "\n".join(plain_parts).strip()
    if html_parts:
        parser = _HTMLTextParser()
        parser.feed(html.unescape("\n".join(html_parts)))
        return "".join(parser.parts).strip()
    return ""


def search_gmail_messages(credentials, query, max_results=5):
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        raise ValueError("Enter a Gmail search query.")
    if not 1 <= int(max_results) <= MAX_GMAIL_SEARCH_RESULTS:
        raise ValueError(
            f"Choose between 1 and {MAX_GMAIL_SEARCH_RESULTS} email results."
        )

    from googleapiclient.discovery import build

    service = build("gmail", "v1", credentials=credentials, cache_discovery=False)
    listed = (
        service.users()
        .messages()
        .list(userId="me", q=query, maxResults=int(max_results))
        .execute()
    )
    results = []
    for listed_message in listed.get("messages", []):
        message = (
            service.users()
            .messages()
            .get(userId="me", id=listed_message["id"], format="full")
            .execute()
        )
        headers = {
            header["name"].lower(): header["value"]
            for header in message.get("payload", {}).get("headers", [])
        }
        body = _message_body(message.get("payload", {}))
        results.append({
            "id": message["id"],
            "thread_id": message.get("threadId"),
            "from": headers.get("from", ""),
            "to": headers.get("to", ""),
            "cc": headers.get("cc", ""),
            "subject": headers.get("subject", ""),
            "date": headers.get("date", ""),
            "snippet": message.get("snippet", "")[:500],
            "body": body[:MAX_EMAIL_BODY_CHARS],
            "body_truncated": len(body) > MAX_EMAIL_BODY_CHARS,
        })
    return results


def validate_outgoing_message(recipient, subject, body, cc=""):
    """Validate and normalise an outgoing email without sending it."""
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Email subject is required.")
    if "\r" in subject or "\n" in subject:
        raise ValueError("Email subject must be a single line.")
    if not isinstance(body, str) or not body.strip():
        raise ValueError("Email body is required.")

    def parse_addresses(value, label, required=False):
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError(f"{label} must be a comma-separated email address list.")
        if not value.strip():
            if required:
                raise ValueError(f"{label} must contain valid comma-separated email addresses.")
            return []
        addresses = [address.strip() for address in value.split(",")]
        if any(not address or not EMAIL_PATTERN.fullmatch(address) for address in addresses):
            raise ValueError(f"{label} must contain valid comma-separated email addresses.")
        return list(dict.fromkeys(addresses))

    to_addresses = parse_addresses(recipient, "To", required=True)
    to_keys = {address.casefold() for address in to_addresses}
    cc_addresses = [a for a in parse_addresses(cc, "Cc") if a.casefold() not in to_keys]
    return {"to": to_addresses, "cc": cc_addresses, "subject": subject.strip(), "body": body.strip()}


def send_gmail_message(credentials, recipient, subject, body, cc=""):
    """Send an email. Callers must have obtained explicit user confirmation first."""
    checked = validate_outgoing_message(recipient, subject, body, cc)
    message = EmailMessage()
    message["To"] = ", ".join(checked["to"])
    if checked["cc"]:
        message["Cc"] = ", ".join(checked["cc"])
    message["Subject"] = checked["subject"]
    message.set_content(checked["body"])
    raw_message = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")

    from googleapiclient.discovery import build

    result = (
        build("gmail", "v1", credentials=credentials, cache_discovery=False)
        .users().messages().send(userId="me", body={"raw": raw_message}).execute()
    )
    return {"message_id": result["id"], "thread_id": result.get("threadId")}


def create_gmail_draft(credentials, recipient, cc_emails, subject, body):
    message = EmailMessage()
    recipient = recipient.strip()
    recipient_addresses = []
    if recipient:
        recipient_addresses = [address.strip() for address in recipient.split(",")]
        if any(not EMAIL_PATTERN.fullmatch(address) for address in recipient_addresses):
            raise ValueError(
                "For a Gmail draft, enter To recipients as comma-separated email addresses."
            )
        message["To"] = ", ".join(recipient_addresses)
    recipient_keys = {address.casefold() for address in recipient_addresses}
    unique_cc = []
    cc_keys = set()
    for address in cc_emails:
        address_key = address.casefold()
        if address_key not in recipient_keys and address_key not in cc_keys:
            unique_cc.append(address)
            cc_keys.add(address_key)
    if unique_cc:
        message["Cc"] = ", ".join(unique_cc)
    message["Subject"] = subject.strip()
    message.set_content(body)
    raw_message = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")

    from googleapiclient.discovery import build

    result = (
        build("gmail", "v1", credentials=credentials, cache_discovery=False)
        .users()
        .drafts()
        .create(userId="me", body={"message": {"raw": raw_message}})
        .execute()
    )
    return {"draft_id": result["id"]}
