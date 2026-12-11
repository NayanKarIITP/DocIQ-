"""
evals/corpus.py

A fixed evaluation corpus: a 16-page handbook for a fictional company
("Kestrel Freight"), plus 40 questions with reference answers and the page
each answer is on.

The company is invented on purpose: the model cannot answer from prior
knowledge, so a correct answer means retrieval found the right text.
Question types:
  fact        paraphrased fact from running text
  identifier  exact codes / config keys (where keyword search matters)
  table       values that only appear inside a table
  multi       needs two pages
  unanswerable  not in the document; the right behaviour is to say so

Pages 9-16 hold no answers. They are distractors with deliberately similar
numbers (other rate limits, other "5 percent" rollouts, other "30 days").
"""

PAGES = [
    {
        "title": "1. Platform overview",
        "text": (
            "Kestrel Freight runs a routing platform for regional trucking fleets. The platform was "
            "launched in March 2021 in Lisbon and now serves 412 fleet operators across Portugal, "
            "Spain and Morocco. Its core product, Wayline, plans multi-stop routes overnight and "
            "re-plans them during the day when a truck is delayed by more than 18 minutes.\n\n"
            "The engineering organisation has 46 engineers split into five teams: Routing, Telemetry, "
            "Billing, Driver Apps and Platform. The Platform team owns shared infrastructure, the "
            "deployment pipeline and the on-call tooling. The chief technology officer is Inês "
            "Carvalho, who joined from a rail logistics company in 2022.\n\n"
            "Wayline's routing engine is written in Rust; every other backend service is written in "
            "Go. The driver apps are built with Kotlin on Android only, because 97 percent of drivers "
            "use Android phones supplied by their fleet."
        ),
    },
    {
        "title": "2. Service architecture",
        "text": (
            "Requests from fleet dashboards enter through an Envoy gateway that terminates TLS and "
            "enforces a limit of 300 requests per minute per fleet. Behind the gateway, services "
            "communicate over gRPC. Asynchronous events, such as GPS pings and delivery "
            "confirmations, travel through a NATS JetStream cluster with three nodes.\n\n"
            "Each truck sends a GPS ping every 20 seconds while moving and every 5 minutes while "
            "parked. The Telemetry service stores pings in TimescaleDB and keeps raw pings for 30 "
            "days before downsampling them to one point per minute.\n\n"
            "Route plans are stored in PostgreSQL 15. The routing engine reads plans through a "
            "read replica so that heavy overnight planning never slows down dashboard queries. "
            "Feature rollouts are controlled with the config key wayline.replan.enabled, which is "
            "switched on per fleet."
        ),
    },
    {
        "title": "3. Incident response",
        "text": (
            "Incidents are graded SEV1 to SEV3. A SEV1 means dispatchers cannot see or change routes "
            "for any fleet; the on-call engineer must acknowledge the page within 5 minutes and post "
            "an update in the #inc-live channel every 15 minutes. A SEV2 affects some fleets or a "
            "single region; acknowledgement is required within 15 minutes. A SEV3 is a degraded "
            "feature with a workaround and is handled in working hours.\n\n"
            "Common error codes: ERR-4471 means the routing engine timed out after 45 seconds while "
            "re-planning, usually because a fleet submitted more than 800 stops at once. ERR-2209 "
            "means a GPS ping was rejected because its timestamp was more than 10 minutes in the "
            "future. ERR-3130 means a billing export failed to reach the accounting partner.\n\n"
            "Every SEV1 and SEV2 needs a written post-mortem within 5 working days. Post-mortems are "
            "blameless and must list at least one action item with an owner."
        ),
    },
    {
        "title": "4. Deployment policy",
        "text": (
            "All services deploy through the same pipeline: a merge to main builds a container, runs "
            "the test suite and deploys to the staging cluster automatically. Production deploys "
            "require a second engineer's approval and roll out as a canary to 5 percent of traffic "
            "for 20 minutes before going to everyone.\n\n"
            "A canary is rolled back automatically if the error rate rises above 1.5 percent or "
            "p99 latency doubles compared with the previous version. Deploys are frozen from Friday "
            "16:00 to Monday 09:00 Lisbon time, and for the whole of the last week of December.\n\n"
            "Database migrations must be backwards compatible for one release, so that the previous "
            "version of a service can still run against the new schema during a rollback. Emergency "
            "fixes during a freeze need approval from the Platform team lead."
        ),
    },
    {
        "title": "5. Data retention",
        "text": (
            "Kestrel keeps each kind of data only as long as it needs it. The table below is the "
            "authoritative retention schedule; anything not listed is deleted after 90 days."
        ),
        "table": [
            ["Data", "Retention", "Storage"],
            ["Raw GPS pings", "30 days", "TimescaleDB"],
            ["Downsampled GPS", "2 years", "TimescaleDB"],
            ["Route plans", "5 years", "PostgreSQL"],
            ["Invoices", "10 years", "S3 Glacier"],
            ["Driver chat messages", "180 days", "PostgreSQL"],
            ["Application logs", "14 days", "Loki"],
        ],
    },
    {
        "title": "6. On-call rotation",
        "text": (
            "Each team runs its own weekly on-call rotation, handing over on Wednesdays at 10:00. "
            "The primary on-call engineer carries the pager; a secondary engineer is paged if the "
            "primary has not acknowledged within the required time. Engineers receive an on-call "
            "allowance of 220 euros per week and a day off after any week with a night-time SEV1.\n\n"
            "New engineers shadow two full rotations before joining as secondary, and must complete "
            "the incident-command training before they can be primary. Pages are routed through "
            "PagerDuty; the escalation policy name for the Routing team is routing-critical."
        ),
    },
    {
        "title": "7. Pricing tiers",
        "text": (
            "Fleets pay a monthly subscription based on the number of active trucks. Prices are in "
            "euros, exclude VAT, and are billed on the first day of each month."
        ),
        "table": [
            ["Tier", "Trucks", "Price per truck", "Re-planning"],
            ["Starter", "up to 25", "19", "No"],
            ["Growth", "26 to 150", "15", "Yes"],
            ["Enterprise", "over 150", "11", "Yes"],
        ],
    },
    {
        "title": "8. Glossary",
        "text": (
            "Dispatcher: the person at a fleet who assigns trucks to routes. Stop: a single pickup or "
            "delivery location. Re-plan: recalculating the remaining stops of a route during the day. "
            "Dwell time: minutes a truck spends at a stop; Wayline assumes 12 minutes unless the "
            "fleet sets its own value. Corridor: a group of motorways that Wayline prefers for "
            "long-distance legs, such as the A1 corridor between Lisbon and Porto."
        ),
    },
    {
        "title": "9. Security policy",
        "text": (
            "All staff sign in through single sign-on with a hardware security key; passwords alone "
            "are not accepted. Laptops lock after 4 minutes of inactivity and must have full-disk "
            "encryption. Production database access is granted for 8 hours at a time through a "
            "request that a second engineer approves.\n\n"
            "Secrets live in Vault and are rotated every 60 days. Customer data may never be copied "
            "to a laptop. Suspected security incidents are reported to the security lead within 30 "
            "minutes, separately from the SEV process used for outages."
        ),
    },
    {
        "title": "10. Customer support",
        "text": (
            "Support is available from 07:00 to 21:00 Lisbon time on working days. Fleets on any tier "
            "can open tickets by email; a first reply is promised within 4 working hours. Phone "
            "support is offered only to fleets with more than 150 trucks.\n\n"
            "Support engineers can see a fleet's routes but cannot change them without the "
            "dispatcher's written consent. Tickets that need an engineer are escalated with the label "
            "needs-eng and are reviewed every morning at 09:30."
        ),
    },
    {
        "title": "11. Public API",
        "text": (
            "Fleets can integrate their own systems through a REST API. Each API key is limited to "
            "60 requests per minute, which is separate from the dashboard limit at the gateway. The "
            "API is versioned by date in a request header; a version is supported for 18 months "
            "after its successor is released.\n\n"
            "Webhooks notify a fleet when a route is re-planned or a stop is completed. A webhook "
            "that fails is retried 6 times over 24 hours, after which it is disabled and the fleet's "
            "administrator is emailed."
        ),
    },
    {
        "title": "12. Driver app releases",
        "text": (
            "The driver app is released every two weeks on a Tuesday. A release first goes to 10 "
            "percent of drivers for 48 hours. If the crash-free rate stays above 99.5 percent, it is "
            "rolled out to everyone.\n\n"
            "The app works offline for up to 6 hours: completed stops are queued on the phone and "
            "uploaded when a connection returns. Phones older than Android 10 are not supported. "
            "Unlike backend services, app releases are allowed on Fridays, because a store review "
            "can take two days."
        ),
    },
    {
        "title": "13. Hiring and onboarding",
        "text": (
            "Engineering interviews have four stages: a recruiter call, a 90-minute pairing "
            "exercise, a system design discussion and a conversation with the team. Candidates hear "
            "back within 3 working days of the final stage.\n\n"
            "New engineers get a laptop on day one and are expected to ship a small change to "
            "production in their first week. Each new joiner has an onboarding buddy for 30 days and "
            "a training budget of 1,200 euros per year."
        ),
    },
    {
        "title": "14. Expenses and travel",
        "text": (
            "Travel between the Lisbon and Porto offices is by train and is booked through the "
            "office manager. Hotel stays are capped at 140 euros per night. Meals while travelling "
            "are reimbursed up to 45 euros per day.\n\n"
            "Expenses must be submitted within 30 days with a receipt and are paid with the next "
            "salary. Purchases above 500 euros need approval from a team lead before the money is "
            "spent."
        ),
    },
    {
        "title": "15. Analytics and reporting",
        "text": (
            "Fleets receive a weekly report every Monday at 06:00 showing on-time deliveries, "
            "kilometres driven and fuel estimates. Reports are computed from downsampled GPS data in "
            "a nightly batch job that starts at 01:30 and usually takes 40 minutes.\n\n"
            "An on-time delivery is one that arrives within 15 minutes of the planned time. Fleets "
            "on the Enterprise tier can export report data to their own warehouse once a day."
        ),
    },
    {
        "title": "16. Testing standards",
        "text": (
            "Every change needs automated tests. The routing engine keeps a library of 250 recorded "
            "real-world days that are replayed before each release to catch regressions in route "
            "quality. A release is blocked if total planned distance grows by more than 2 percent.\n\n"
            "Load tests run weekly against staging at three times normal peak traffic. Flaky tests "
            "are quarantined within 24 hours and must be fixed or deleted within 10 days."
        ),
    },
]

# page = 1-based page number(s) holding the answer; [] for unanswerable.
QUESTIONS = [
    # ── fact ──
    {"q": "In which city and year did the platform launch?", "a": "Lisbon, in March 2021.", "pages": [1], "type": "fact"},
    {"q": "How many fleet operators use the platform?", "a": "412 fleet operators.", "pages": [1], "type": "fact"},
    {"q": "How late does a truck have to be before Wayline re-plans its route?", "a": "More than 18 minutes.", "pages": [1], "type": "fact"},
    {"q": "What language is the routing engine written in?", "a": "Rust.", "pages": [1], "type": "fact"},
    {"q": "Why are the driver apps only built for Android?", "a": "97 percent of drivers use Android phones supplied by their fleet.", "pages": [1], "type": "fact"},
    {"q": "Who is the CTO?", "a": "Inês Carvalho.", "pages": [1], "type": "fact"},
    {"q": "How many engineers work at the company?", "a": "46 engineers in five teams.", "pages": [1], "type": "fact"},
    {"q": "What is the rate limit at the gateway?", "a": "300 requests per minute per fleet.", "pages": [2], "type": "fact"},
    {"q": "How often does a moving truck report its position?", "a": "Every 20 seconds.", "pages": [2], "type": "fact"},
    {"q": "Why does the routing engine read from a replica?", "a": "So heavy overnight planning never slows down dashboard queries.", "pages": [2], "type": "fact"},
    {"q": "How quickly must on-call acknowledge the most severe kind of incident?", "a": "Within 5 minutes (SEV1).", "pages": [3], "type": "fact"},
    {"q": "How soon after a serious incident is a post-mortem due?", "a": "Within 5 working days for SEV1 and SEV2.", "pages": [3], "type": "fact"},
    {"q": "What share of traffic does a canary receive, and for how long?", "a": "5 percent of traffic for 20 minutes.", "pages": [4], "type": "fact"},
    {"q": "When are production deploys not allowed?", "a": "Friday 16:00 to Monday 09:00 Lisbon time, and the whole last week of December.", "pages": [4], "type": "fact"},
    {"q": "What triggers an automatic canary rollback?", "a": "Error rate above 1.5 percent or p99 latency doubling versus the previous version.", "pages": [4], "type": "fact"},
    {"q": "What allowance do engineers get for a week on call?", "a": "220 euros per week.", "pages": [6], "type": "fact"},
    {"q": "When do on-call rotations hand over?", "a": "Wednesdays at 10:00.", "pages": [6], "type": "fact"},
    {"q": "What does a new engineer need before becoming primary on-call?", "a": "Shadow two full rotations and complete incident-command training.", "pages": [6], "type": "fact"},
    {"q": "What dwell time does Wayline assume by default?", "a": "12 minutes.", "pages": [8], "type": "fact"},
    # ── identifier ──
    {"q": "What does ERR-4471 mean?", "a": "The routing engine timed out after 45 seconds while re-planning, usually because more than 800 stops were submitted.", "pages": [3], "type": "identifier"},
    {"q": "What causes ERR-2209?", "a": "A GPS ping rejected because its timestamp was more than 10 minutes in the future.", "pages": [3], "type": "identifier"},
    {"q": "What is ERR-3130?", "a": "A billing export failed to reach the accounting partner.", "pages": [3], "type": "identifier"},
    {"q": "What does the config key wayline.replan.enabled control?", "a": "Whether re-planning is switched on, per fleet.", "pages": [2], "type": "identifier"},
    {"q": "Which channel gets SEV1 updates?", "a": "#inc-live, every 15 minutes.", "pages": [3], "type": "identifier"},
    {"q": "What is the PagerDuty escalation policy for the Routing team called?", "a": "routing-critical.", "pages": [6], "type": "identifier"},
    {"q": "Which message system carries GPS pings between services?", "a": "A three-node NATS JetStream cluster.", "pages": [2], "type": "identifier"},
    # ── table ──
    {"q": "How long are invoices kept, and where?", "a": "10 years, in S3 Glacier.", "pages": [5], "type": "table"},
    {"q": "How long are application logs retained?", "a": "14 days, in Loki.", "pages": [5], "type": "table"},
    {"q": "How long are driver chat messages stored?", "a": "180 days.", "pages": [5], "type": "table"},
    {"q": "What is the retention period for route plans?", "a": "5 years.", "pages": [5], "type": "table"},
    {"q": "What is the per-truck price on the Growth tier?", "a": "15 euros per truck per month.", "pages": [7], "type": "table"},
    {"q": "Does the Starter tier include re-planning?", "a": "No.", "pages": [7], "type": "table"},
    {"q": "Which tier applies to a fleet of 200 trucks and what does each truck cost?", "a": "Enterprise, 11 euros per truck.", "pages": [7], "type": "table"},
    # ── multi ──
    {"q": "How long are raw GPS pings kept, and what happens to them afterwards?", "a": "30 days, then downsampled to one point per minute and kept for 2 years.", "pages": [2, 5], "type": "multi"},
    {"q": "If a fleet with 30 trucks wants automatic re-planning, which tier and which config key are involved?", "a": "The Growth tier (re-planning included) and the key wayline.replan.enabled.", "pages": [2, 7], "type": "multi"},
    # ── unanswerable ──
    {"q": "What is the company's annual revenue?", "a": "", "pages": [], "type": "unanswerable"},
    {"q": "Which cloud provider hosts the platform?", "a": "", "pages": [], "type": "unanswerable"},
    {"q": "How many trucks are on the road on an average day?", "a": "", "pages": [], "type": "unanswerable"},
    {"q": "Does Kestrel offer an iOS driver app?", "a": "No; the driver apps are Android only.", "pages": [1], "type": "fact"},
    {"q": "What is the name of the Billing team lead?", "a": "", "pages": [], "type": "unanswerable"},
]


def build_pdf() -> bytes:
    """Render PAGES into a PDF with real, ruled tables (so table extraction is exercised)."""
    import fitz

    doc = fitz.open()
    for p in PAGES:
        page = doc.new_page(width=595, height=842)  # A4
        page.insert_textbox(fitz.Rect(56, 56, 539, 90), p["title"], fontsize=16, fontname="hebo")
        overflow = page.insert_textbox(fitz.Rect(56, 96, 539, 520), p["text"], fontsize=10.5, fontname="helv", lineheight=1.35)
        if overflow < 0:
            raise ValueError(f"text overflows on page {p['title']!r}")
        if "table" in p:
            rows = p["table"]
            ncol = len(rows[0])
            x0, y0, w, h = 56, 300, (539 - 56) / ncol, 24
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    rect = fitz.Rect(x0 + c * w, y0 + r * h, x0 + (c + 1) * w, y0 + (r + 1) * h)
                    page.draw_rect(rect, color=(0, 0, 0), width=0.7)
                    page.insert_textbox(rect + (5, 6, -4, 0), cell, fontsize=10, fontname="hebo" if r == 0 else "helv")
    return doc.tobytes()
