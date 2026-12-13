"""Generate a SAMPLE HR policy PDF for demos, tests and the retrieval evaluation.

Usage:  python -m scripts.make_sample_policy_pdf [output.pdf]
Your real HR_Knowledge.pdf is never touched by this script.
"""
import sys
from pathlib import Path

SECTIONS = [
    ("HR-01. Leave Policy", [
        "Every full-time employee receives 12 days of paid annual leave per calendar year. Leave is counted in working days; weekends and company holidays are not deducted.",
        "Annual leave must be requested at least 3 working days in advance through the HR portal and needs manager approval. Up to 5 unused days may be carried forward to the next calendar year.",
        "Sick leave: employees receive 6 days of paid sick leave per year. A medical certificate is required when sick leave lasts more than 2 consecutive working days.",
        "Unpaid leave may be granted by the department manager for up to 30 days in exceptional circumstances."]),
    ("HR-02. Working Hours and Attendance", [
        "Standard working hours are 9:30 AM to 6:00 PM, Monday to Friday, with a 45 minute lunch break.",
        "Employees must record check-in and check-out in the HR portal every working day. Arriving more than 15 minutes late on 3 or more days in a month is flagged to the line manager.",
        "Overtime must be approved in advance by the manager. Approved overtime is compensated with time off in lieu."]),
    ("HR-03. Remote Work Policy", [
        "Employees may work remotely up to 2 days per week with prior approval from their manager.",
        "Remote workers must be available during core hours of 11:00 AM to 4:00 PM and must use the company VPN when accessing internal systems.",
        "Remote work is a privilege and can be withdrawn if performance or availability suffers."]),
    ("HR-04. Code of Conduct and Anti-Harassment", [
        "The company has zero tolerance for harassment, discrimination or bullying of any kind, whether in person or online.",
        "Employees must treat colleagues, clients and vendors with respect. Gifts worth more than 50 USD from clients or vendors must be declared to HR.",
        "Any violation of the code of conduct may lead to disciplinary action up to and including termination."]),
    ("HR-05. Grievance and Whistleblowing", [
        "An employee with a grievance should submit a written complaint to HR. HR acknowledges every complaint within 3 working days and aims to conclude the investigation within 30 days.",
        "Whistleblowing reports about fraud, safety violations or legal breaches can be made confidentially to the HR head. Retaliation against a person who reports in good faith is prohibited."]),
    ("HR-06. Parental Leave", [
        "Maternity leave: eligible employees receive 26 weeks of paid maternity leave. Paternity leave: 2 weeks of paid leave, to be taken within 6 months of the child's birth.",
        "Adoptive parents are entitled to the same leave as birth parents. Employees should notify HR at least 8 weeks before the expected start of parental leave."]),
    ("HR-07. Expense Reimbursement", [
        "Business expenses must be submitted within 30 days of being incurred with original receipts attached.",
        "Expenses above 200 USD need prior written approval from the department manager. Air travel is reimbursed at economy class unless the flight is longer than 6 hours.",
        "Reimbursements are paid with the next monthly payroll cycle after approval."]),
    ("HR-08. Information Security Policy", [
        "Passwords must be at least 12 characters long and multi-factor authentication is mandatory for email and the HR portal. Sharing credentials is strictly prohibited.",
        "Lost devices and suspected security incidents must be reported to the IT security team within 24 hours. Company data must not be stored on personal cloud accounts."]),
    ("HR-09. Notice Period and Exit", [
        "Permanent employees must give 60 days written notice of resignation. Employees on probation must give 15 days notice.",
        "During the notice period the employee completes a handover plan. On the last working day the employee returns all company assets and attends an exit interview with HR.",
        "The full and final settlement is processed within 45 days after the last working day."]),
    ("HR-10. Onboarding and Probation", [
        "New employees complete an induction in their first week covering company policies, tools and security training.",
        "The probation period is 3 months. Performance is reviewed at the end of probation and confirmation is communicated in writing by HR."]),
]


def build_pdf(path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph("SAMPLE HR Policy Handbook (demonstration only, not real company policy)", styles["Title"]),
             Spacer(1, 12)]
    for index, (title, paragraphs) in enumerate(SECTIONS):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Heading2"]))
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)
    return Path(path)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "sample" / "HR_Knowledge_SAMPLE.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Wrote", build_pdf(target))
