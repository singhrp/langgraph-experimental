---
name: incident-triage
description: Triage production incidents, classify severity, isolate blast radius, coordinate response roles, and draft structured incident updates and postmortem notes.
---

# Incident Triage Skill

Use this playbook when investigating an alert, outage, degraded service, or live production incident.

## 1. Establish Situational Awareness First
- Capture the exact **start time** (UTC and local), **detection source** (alert, customer report, synthetic check, or deploy), and **current symptoms**.
- Never jump straight to guessing root cause without checking whether the issue is actively worsening, flapping, or stabilized.
- Check recent changes first: deployments, feature flag flips, config updates, schema migrations, traffic spikes, or upstream dependency outages.

## 2. Assign Severity & Blast Radius
Classify severity using impact and urgency rather than guesswork:
- **SEV-1 (Critical):** Full outage or severe degradation affecting core user journeys, revenue, safety, or data integrity; requires immediate swarm/response and frequent status updates.
- **SEV-2 (High):** Major feature degraded or partial outage with a workaround or limited segment impact; requires prompt mitigation and regular updates.
- **SEV-3 (Medium):** Minor degradation, isolated non-critical component failure, or elevated error rate within error budget; handle during active hours or scheduled triage.
- **SEV-4 (Low):** Cosmetic issue, single-user anomaly, or informational alert with no user impact.

Document the **blast radius**:
- Affected services, endpoints, regions, tenants, or user cohorts.
- Quantified impact (error rate, latency p95/p99, failed transactions, queue lag, or affected count).

## 3. Run Hypothesis-Driven Triage
1. **Verify scope:** Confirm whether metrics match user reports and check if the problem is global, regional, or single-AZ/node.
2. **Isolate the layer:** Separate client/network/CDN, edge/auth/API gateway, application/workers, database/cache/queues, and third-party dependencies.
3. **Form one falsifiable hypothesis at a time:** State what you expect to see in logs, traces, or metrics if the hypothesis is true, then check.
4. **Prioritize mitigation over root-cause perfection:** Roll back a bad release, flip a kill switch, shed load, scale capacity, or fail over before spending 45 minutes proving why a bug happened.

## 4. Guardrails & Communication
- **Protect state:** Avoid destructive commands (`DROP`, `TRUNCATE`, unverified mass deletes/updates, force-resets) during active triage unless verified and approved.
- **Keep a timeline:** Record key timestamps (detected, acknowledged, mitigated, resolved) and every major action taken.
- **Communicate clearly:** Separate *confirmed facts*, *active hypotheses*, *mitigation actions in progress*, and *next check-in time*. Avoid internal jargon in external/customer updates.

## 5. Required Output Structure
When triaging an incident from user notes, logs, or alerts, organize the response using these sections:
1. **Severity & Summary:** Assigned SEV level, one-sentence impact summary, and current status (`Investigating`, `Mitigating`, or `Monitoring`).
2. **Blast Radius & Signals:** Affected components/users and key metrics or error patterns observed.
3. **Top Hypotheses & Checks:** Ranked hypotheses with the exact log/metric/config check to confirm or rule each out.
4. **Immediate Mitigation Steps:** Safe, reversible actions to reduce impact right now (plus what *not* to do yet).
5. **Status Update Draft & Timeline:** A concise stakeholder update and a running timestamped log template.