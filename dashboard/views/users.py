from datetime import datetime

import pandas as pd
import streamlit as st

from common import current_user, page_header, require, store
from labguard.security import ROLES, Accounts

page_header("Users and audit", "Who can use LabGuard, with which role, and a record of every important action.")
require("manage_users")
acc = Accounts(store())
me = current_user()["username"]

ROLE_HELP = {"viewer": "sees live views, incidents, analytics and reports",
             "operator": "viewer + starts/stops cameras and reviews incidents",
             "admin": "operator + settings, zones, notifications and users"}

tab_u, tab_a = st.tabs(["Users", "Audit log"])

with tab_u:
    users = store().users()
    st.dataframe(pd.DataFrame([{
        "Username": u["username"], "Name": u["display_name"], "Role": u["role"].capitalize(),
        "Active": bool(u["active"]),
        "Last sign-in": datetime.fromtimestamp(u["last_login_ts"]) if u.get("last_login_ts") else None,
        "Created": datetime.fromtimestamp(u["created_ts"]),
    } for u in users]), hide_index=True, width="stretch", column_config={
        "Last sign-in": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm"),
        "Created": st.column_config.DatetimeColumn(format="DD MMM YYYY")})
    st.caption(" · ".join(f"**{r.capitalize()}**: {h}" for r, h in ROLE_HELP.items()))

    left, right = st.columns(2, gap="large")
    with left, st.form("add_user", clear_on_submit=True):
        st.markdown("**Add a user**")
        name = st.text_input("Full name")
        username = st.text_input("Username", placeholder="lowercase, e.g. priya.s")
        role = st.selectbox("Role", ROLES, index=1, format_func=lambda r: f"{r.capitalize()} - {ROLE_HELP[r]}")
        pw = st.text_input("Initial password", type="password",
                           help="At least 8 characters with a capital letter and a digit. Share it with the user "
                                "privately and ask them to keep it secret.")
        if st.form_submit_button("Add user", icon=":material/person_add:", type="primary"):
            problem = acc.create(username, pw, role, name, actor=me)
            (st.error(problem) if problem else st.success(f"Added {username.strip().lower()}."))
    with right, st.form("edit_user"):
        st.markdown("**Change a user**")
        target = st.selectbox("User", [u["username"] for u in users])
        new_role = st.selectbox("Role", ROLES, index=ROLES.index(next(u["role"] for u in users if u["username"] == target))
                                if users else 0)
        active = st.toggle("Account active", value=bool(next((u["active"] for u in users if u["username"] == target), 1)))
        new_pw = st.text_input("New password (leave empty to keep)", type="password")
        if st.form_submit_button("Save changes", icon=":material/save:"):
            msgs = []
            cur = next(u for u in users if u["username"] == target)
            if new_role != cur["role"]:
                msgs.append(acc.set_role(target, new_role, me))
            if active != bool(cur["active"]):
                msgs.append(acc.set_active(target, active, me))
            if new_pw:
                msgs.append(acc.set_password(target, new_pw, me))
            errors = [m for m in msgs if m]
            if errors:
                st.error(" ".join(errors))
            else:
                st.success("Saved.")
                st.rerun()

with tab_a:
    log = store().audit_log(1000)
    if not log:
        st.caption("No actions recorded yet.")
    else:
        df = pd.DataFrame([{"Time": datetime.fromtimestamp(a["ts"]), "User": a["username"] or "-",
                            "Action": a["action"].replace("_", " "), "Detail": a["detail"] or ""} for a in log])
        f1, f2 = st.columns(2)
        who = f1.multiselect("User", sorted(df["User"].unique()))
        what = f2.multiselect("Action", sorted(df["Action"].unique()))
        if who:
            df = df[df["User"].isin(who)]
        if what:
            df = df[df["Action"].isin(what)]
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Time": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm:ss")})
        st.download_button("Export audit log (CSV)", df.to_csv(index=False).encode("utf-8"), "labguard_audit_log.csv",
                           "text/csv", icon=":material/download:")
