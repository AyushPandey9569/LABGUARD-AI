from datetime import datetime

import pandas as pd
import streamlit as st

from common import (audit, require, banner, cameras, cfg, chip, job_running, kpi_cards, page_header, start_notifier, stop_notifier,
                    store, zone_names)
from labguard.config import load_local_overrides, save_local_overrides
from labguard.notify.channels import build_channels, secret, set_secret
from labguard.notify.service import NotificationService, Recipient

page_header("Notifications", "Who is told about incidents, how, and when unreviewed incidents escalate.")
require("configure")

c = cfg()
settings = c.get("notifications") or {}
allow = bool(c.get("privacy.allow_network_alerts", False))
running = job_running("notify")
recips = [Recipient.from_dict(r) for r in settings.get("recipients") or [] if (r or {}).get("name")]
channels = build_channels(settings)
log = store().notifications(500)
today = datetime.combine(datetime.now().date(), datetime.min.time()).timestamp()


def save(update: dict) -> None:
    local = load_local_overrides()
    local["notifications"] = {**(local.get("notifications") or {}), **update}
    save_local_overrides(local)
    audit("notifications_changed", ", ".join(sorted(update)))


# ------------------------------------------------------------------ status
if not settings.get("enabled"):
    banner("idle", "Notifications are off", "Add recipients below, then switch notifications on.")
elif not allow:
    banner("warning", "Sending is blocked", "Allow network alerts below - until then nothing leaves this computer.")
elif not running:
    banner("warning", "Notification service is not running", "Start it below (it also starts with any camera).")
else:
    banner("ok", "Notifications active", f"{len([r for r in recips if r.enabled])} recipient(s); escalation after "
           f"{(settings.get('escalation') or {}).get('tier2_after_min', 5)} and "
           f"{(settings.get('escalation') or {}).get('tier3_after_min', 15)} minutes.")
kpi_cards([
    {"label": "Service", "value": "Running" if running else "Stopped", "tone": "green" if running else "gray"},
    {"label": "Recipients", "value": len([r for r in recips if r.enabled]), "tone": "blue"},
    {"label": "Sent today", "value": sum(1 for n in log if n["ts"] >= today and n["ok"]), "tone": "blue"},
    {"label": "Failed today", "value": sum(1 for n in log if n["ts"] >= today and not n["ok"]),
     "tone": "red" if any(n["ts"] >= today and not n["ok"] for n in log) else "gray"},
    {"label": "Channels ready", "value": " ".join(k for k, ch in channels.items() if getattr(ch, "configured", True))
     or "none", "tone": "blue"},
])

a, b, d = st.columns([2, 2, 3], vertical_alignment="center")
on = a.toggle("Notifications on", value=bool(settings.get("enabled", False)))
net = b.toggle("Allow network alerts", value=allow,
               help="Master switch. Off = nothing (email, Telegram, webhooks) ever leaves this computer.")
if on != bool(settings.get("enabled", False)):
    save({"enabled": on})
    st.rerun()
if net != allow:
    local = load_local_overrides()
    local.setdefault("privacy", {})["allow_network_alerts"] = net
    save_local_overrides(local)
    st.rerun()
with d:
    if running:
        if st.button("Stop service", icon=":material/stop:"):
            stop_notifier()
            st.rerun()
    elif st.button("Start service", icon=":material/play_arrow:", type="primary", disabled=not on):
        start_notifier()
        st.rerun()

tab_r, tab_e, tab_c, tab_l = st.tabs(["Recipients", "Escalation and summary", "Channels", "Log"])

# ------------------------------------------------------------------ recipients
with tab_r:
    st.caption("Tier 1 is told immediately. Tier 2 and 3 are told only when a high or critical incident is still not "
               "reviewed after the escalation delay. Leave Cameras empty for all cameras.")
    cam_ids = [cm.id for cm in cameras()]
    rows = [{"enabled": r.enabled, "name": r.name, "role": r.role, "tier": r.tier, "min_level": r.min_level,
             "cameras": ", ".join(r.cameras), "email": r.email, "telegram_chat_id": r.telegram_chat_id,
             "webhook_url": r.webhook_url, "daily_summary": r.daily_summary} for r in recips]
    if not rows:
        rows = [{"enabled": True, "name": "", "role": "Lab supervisor", "tier": 1, "min_level": "MEDIUM", "cameras": "",
                 "email": "", "telegram_chat_id": "", "webhook_url": "", "daily_summary": False}]
    edited = st.data_editor(pd.DataFrame(rows), num_rows="dynamic", hide_index=True, width="stretch", column_config={
        "enabled": st.column_config.CheckboxColumn("On", width="small"),
        "name": st.column_config.TextColumn("Name", required=True),
        "role": st.column_config.SelectboxColumn("Role", options=["Lab supervisor", "Safety officer", "Safety manager",
                                                                   "Facility head", "Security", "Other"]),
        "tier": st.column_config.SelectboxColumn("Tier", options=[1, 2, 3], required=True, width="small"),
        "min_level": st.column_config.SelectboxColumn("From level", options=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                                                      required=True),
        "cameras": st.column_config.TextColumn("Cameras", help=f"Comma-separated ids ({', '.join(cam_ids)}); "
                                                               "empty = all"),
        "email": st.column_config.TextColumn("Email"),
        "telegram_chat_id": st.column_config.TextColumn("Telegram chat id"),
        "webhook_url": st.column_config.TextColumn("Teams/Slack webhook"),
        "daily_summary": st.column_config.CheckboxColumn("Daily summary", width="small"),
    }, key="recipients")
    if st.button("Save recipients", icon=":material/save:", type="primary"):
        out = []
        for r in edited.to_dict("records"):
            if not str(r.get("name") or "").strip():
                continue
            r["cameras"] = [x.strip() for x in str(r.get("cameras") or "").split(",") if x.strip()]
            r["tier"] = int(r.get("tier") or 1)
            out.append({k: ("" if v is None or (isinstance(v, float) and pd.isna(v)) else v) for k, v in r.items()})
        save({"recipients": out})
        st.success(f"Saved {len(out)} recipient(s).")
        st.rerun()

    if recips:
        st.divider()
        t1, t2 = st.columns([3, 1], vertical_alignment="bottom")
        who = t1.selectbox("Send a test message to", [r.name for r in recips])
        if t2.button("Send test", icon=":material/send:", disabled=not allow, width="stretch"):
            svc = NotificationService(store(), channels, settings, allow)
            result = svc.send_test(next(r for r in recips if r.name == who))
            for ch, res in (result or {"-": "no address configured for this recipient"}).items():
                (st.success if res == "sent" else st.error)(f"{ch}: {res}")
        if not allow:
            t1.caption("Allow network alerts first.")

# ------------------------------------------------------------------ escalation
with tab_e:
    esc = settings.get("escalation") or {}
    ds = settings.get("daily_summary") or {}
    with st.form("escalation"):
        a, b, d = st.columns(3)
        levels = a.multiselect("Escalate these levels", ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                               default=esc.get("levels") or ["HIGH", "CRITICAL"])
        t2 = b.number_input("Tier 2 after (minutes unreviewed)", 1, 240, int(esc.get("tier2_after_min", 5)))
        t3 = d.number_input("Tier 3 after (minutes unreviewed)", 1, 480, int(esc.get("tier3_after_min", 15)))
        a, b, d = st.columns(3)
        summary_on = a.toggle("Daily summary", bool(ds.get("enabled", False)),
                              help="A summary of the day to recipients marked 'Daily summary'")
        summary_time = b.text_input("Send summary at (HH:MM)", ds.get("time", "18:00"))
        app_url = d.text_input("Link in messages", settings.get("app_url", "http://localhost:8501"),
                               help="Address of this app for recipients on the same network")
        if st.form_submit_button("Save", icon=":material/save:", type="primary"):
            save({"escalation": {"levels": levels, "tier2_after_min": int(t2), "tier3_after_min": int(max(t3, t2))},
                  "daily_summary": {"enabled": summary_on, "time": summary_time}, "app_url": app_url})
            st.success("Saved.")
    st.markdown("**Example message**")
    st.code("[LabGuard] CRITICAL: Person down - Chemistry Lab A\n\n"
            "Person down detected by camera Chemistry Lab A at 14:22:05 on Thu 26 Nov 2026.\n"
            "Risk 75/100 (CRITICAL). Person 1. Zone: -. Status: still active.\n\n"
            "Person #1 appears to have fallen or is lying on the floor for 12 s (avg confidence 0.90).\n\n"
            "Review it in LabGuard: http://localhost:8501/incidents (incident 128).", language=None)

# ------------------------------------------------------------------ channels
with tab_c:
    em = settings.get("email") or {}
    with st.form("email"):
        st.markdown("**Email (SMTP)**")
        a, b, d = st.columns([3, 1, 2])
        host = a.text_input("SMTP server", em.get("host", ""), placeholder="e.g. smtp.office365.com")
        port = b.number_input("Port", 1, 65535, int(em.get("port", 587)))
        security = d.selectbox("Security", ["starttls", "ssl", "none"],
                               index=["starttls", "ssl", "none"].index(em.get("security", "starttls")))
        a, b, d = st.columns(3)
        user = a.text_input("Username", em.get("username", ""))
        sender = b.text_input("Send as", em.get("sender", ""), placeholder="labguard@your-org")
        pw = d.text_input("Password / app password", type="password",
                          placeholder="saved" if secret("LABGUARD_SMTP_PASSWORD") else "",
                          help="Stored only in the .env file on this computer (never in settings or git).")
        if st.form_submit_button("Save email settings", icon=":material/save:"):
            save({"email": {"host": host, "port": int(port), "security": security, "username": user,
                            "sender": sender}})
            if pw:
                set_secret("LABGUARD_SMTP_PASSWORD", pw)
            st.success("Saved.")
    with st.form("telegram"):
        st.markdown("**Telegram**")
        tok = st.text_input("Bot token", type="password", placeholder="saved" if secret("LABGUARD_TELEGRAM_TOKEN") else "",
                            help="From @BotFather. Each recipient needs their chat id. Stored only in .env.")
        if st.form_submit_button("Save Telegram token", icon=":material/save:") and tok:
            set_secret("LABGUARD_TELEGRAM_TOKEN", tok)
            st.success("Saved.")
    st.markdown("**Microsoft Teams / Slack**")
    st.caption("Create an incoming webhook for the channel in Teams or Slack, and paste its URL in the recipient's "
               "'Teams/Slack webhook' column. No other setup is needed.")

# ------------------------------------------------------------------ log
with tab_l:
    if not log:
        st.caption("Nothing sent yet.")
    else:
        names = {r.key: r.name for r in recips}
        st.dataframe(pd.DataFrame([{
            "Time": datetime.fromtimestamp(n["ts"]), "Recipient": names.get(n["recipient"], n["recipient"]),
            "Channel": n["channel"], "Tier": {0: "summary", 1: "immediate"}.get(n["tier"], f"escalation {n['tier']}"),
            "Result": "sent" if n["ok"] else "failed", "Subject": n["subject"], "Detail": n["detail"],
        } for n in log]), hide_index=True, width="stretch",
            column_config={"Time": st.column_config.DatetimeColumn(format="DD MMM HH:mm:ss")})
