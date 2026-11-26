import streamlit as st

from common import GLOSSARY, cfg, page_header
from labguard.reasoning.rules import RULE_REGISTRY

page_header("Help", "How to use LabGuard AI, what each alert means, and what to do when something looks wrong.")

c = cfg()
t_start, t_rules, t_how, t_roles, t_fix, t_about = st.tabs(
    ["Quick start", "Alerts explained", "How detection works", "Roles", "Troubleshooting", "About"])

with t_start:
    st.markdown("""
#### First-time setup (administrator)
1. **Settings > Cameras** - add each camera: a webcam number, an IP camera address (`rtsp://...`) or a video file.
2. **Zones** - for each camera, click on its picture to outline areas:
   *restricted* (nobody may enter), *hazard* (gloves needed, no phones), *excluded* (ignored: posters, toys, rest areas).
3. **Notifications** - add the people to inform (supervisor, safety manager...), how (email, Telegram, Teams/Slack)
   and when to escalate. Switch on *Allow network alerts* when you are ready to send.
4. **Users and audit** - add operators and viewers.

#### Every day (operator)
1. **Cameras** - press *Start all*. Cameras keep running even if this window is closed, and restart by themselves
   if they crash.
2. **Overview** shows the safety status and what needs attention. A **pop-up alert** appears for every high or
   critical incident on any page.
3. **Incidents** - review each alert: *Confirm violation* or *Not a violation*. Reviewing stops escalation, and the
   verdicts measure how accurate each rule is (Analytics > Detection quality).
4. **Reports** - export a PDF or CSV for a day, week or month.
""")

with t_rules:
    rows = {
        "V1_no_goggles": ("No safety goggles detected on the face", "Practical session mode on"),
        "V2_no_lab_coat": ("No lab coat detected on the upper body", "Practical session mode on"),
        "V3_no_gloves": ("Bare hands detected", "Hands inside a hazard zone"),
        "V4_restricted_zone": ("Feet inside a restricted zone", "Always"),
        "V5_lone_worker": ("Only one person in view", "After hours"),
        "V6_eat_drink": ("Food or drink held at the mouth", "Always"),
        "V7_phone_hazard": ("Phone in hand", "Person in a hazard zone"),
        "V8_fall": ("Body horizontal (torso over 60 degrees from upright)", "Always - always CRITICAL"),
        "V9_running": ("Moving faster than 1.5 body-heights per second, legs visible", "Always"),
    }
    md = "| Alert | Triggered by | Applies when | Confirmed after |\n|---|---|---|---|\n"
    for rid, (cue, when) in rows.items():
        md += (f"| **{RULE_REGISTRY[rid].label.capitalize()}** | {cue} | {when} | "
               f"{float(c.rules.get(rid, {}).get('t_confirm_s', c.get('temporal.t_confirm_s', 2))):g} s |\n")
    st.markdown(md)
    st.caption("Risk levels: LOW < 25 <= MEDIUM < 50 <= HIGH < 75 <= CRITICAL. The risk score rises with the rule's "
               "severity, how long the violation lasts, being inside a hazard zone, and repeats by the same person.")

with t_how:
    st.markdown("""
LabGuard does not raise an alert from a single video frame. For every person and every rule it keeps a small state
machine:

* **Suspected** when the violation is first seen.
* **Confirmed** (alert raised) only when it lasts for the rule's confirmation time **and** is seen in most of the
  recent frames - a single wrong detection never becomes an alert.
* **Resolved** only after the person has been compliant for a few seconds, so a flicker does not end it early.
* If the same person repeats it within a minute, the earlier incident is **reopened** instead of a duplicate alert.
* Frames where the rule cannot be checked (face turned away) are skipped, not counted as compliant.

Each alert stores a snapshot, a short clip from before to after, the detection confidence and a plain-language
explanation.
""")
    st.markdown("**Definitions**")
    for term, text in GLOSSARY.items():
        st.markdown(f"- **{term}.** {text}")

with t_roles:
    st.markdown("""
| Role | Can |
|---|---|
| **Viewer** | See everything: live views, activity, map, incidents, analytics, reports |
| **Operator** | Viewer + start/stop cameras, switch session mode, review incidents |
| **Admin** | Operator + settings, cameras, zones, notifications, users; sees the audit log |

Every sign-in, camera start/stop, review and settings change is recorded in the audit log.
""")

with t_fix:
    st.markdown("""
| Problem | What to do |
|---|---|
| A camera shows *Offline* | Check the cable / network and the source on Settings > Cameras. The watchdog retries automatically (up to 5 times an hour); see the system issue on Overview. |
| Video is choppy or FPS is low | Other heavy programs share the graphics card. On Settings > Detection keep input sizes at 640. |
| An object is detected as a person | Draw an **excluded** zone around it on the Zones page. |
| Repeated false alerts for one rule | Mark them *Not a violation* - they are saved for retraining - and check Analytics > Detection quality. An administrator can raise that rule's confirmation time on Settings > Rules. |
| Goggles / lab coat / gloves alerts never appear | The PPE model must be set (Settings > Detection) and practical session mode on. |
| No emails or messages arrive | Notifications page: service running, *Allow network alerts* on, then use *Send test*. |
""")

with t_about:
    ppe = c.get("models.ppe.weights") or "not configured"
    st.markdown(f"""
**LabGuard AI 1.3** - context-aware laboratory safety monitoring.

* Person detection and pose: YOLO11 pose model with ByteTrack tracking
* Objects: YOLO11 (phones, cups, bottles, food) - PPE model: `{ppe}`
* PPE model accuracy on validation data: mAP@0.5 0.81 (goggles, lab coats, gloves and their absence)
* All video and analysis run on this computer. Nothing is sent anywhere unless notifications with network
  alerts are switched on, and then only text.
* Evidence and incidents are deleted automatically after {c.get('privacy.retention_days', 30)} days.
""")
