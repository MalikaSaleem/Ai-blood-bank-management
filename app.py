"""AI Blood Bank Management System (educational demo, not for clinical use).

Colab / Gradio:  python app.py
Streamlit:       streamlit run app.py
"""
import random
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

DB = "bloodbank.db"
GROUPS = ["O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+"]
# Red cell compatibility: patient group -> donor groups, in order of preference
COMPATIBLE = {
    "O-": ["O-"],
    "O+": ["O+", "O-"],
    "A-": ["A-", "O-"],
    "A+": ["A+", "A-", "O+", "O-"],
    "B-": ["B-", "O-"],
    "B+": ["B+", "B-", "O+", "O-"],
    "AB-": ["AB-", "A-", "B-", "O-"],
    "AB+": ["AB+", "AB-", "A+", "A-", "B+", "B-", "O+", "O-"],
}
# Demo rules: confirm against your blood bank's official policy
MIN_AGE, MAX_AGE, MIN_WEIGHT, GAP_DAYS, SHELF_DAYS = 18, 65, 50, 90, 42


@contextmanager
def db():
    con = sqlite3.connect(DB)
    try:
        with con:  # commits on success, rolls back on error
            yield con
    finally:
        con.close()


def query(sql, args=()):
    with db() as con:
        return pd.read_sql_query(sql, con, params=args)


def init_db():
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS donors(id INTEGER PRIMARY KEY, name TEXT,
            age INT, weight REAL, grp TEXT, city TEXT, phone TEXT, last_donation TEXT);
        CREATE TABLE IF NOT EXISTS units(id INTEGER PRIMARY KEY, grp TEXT,
            collected TEXT, status TEXT DEFAULT 'available');
        CREATE TABLE IF NOT EXISTS usage(day TEXT, grp TEXT, qty INT);
        """)
        if con.execute("SELECT COUNT(*) FROM donors").fetchone()[0]:
            return
        # Made-up sample data so the screens and forecast work on first run
        rng, today = random.Random(42), date.today()
        for i in range(1, 25):
            last = today - timedelta(days=rng.randint(20, 250))
            con.execute("INSERT INTO donors VALUES(NULL,?,?,?,?,?,?,?)",
                        (f"Demo Donor {i}", rng.randint(19, 55), rng.randint(52, 90),
                         GROUPS[i % 8], rng.choice(["Lahore", "Karachi", "Islamabad"]),
                         "0000-0000000", last.isoformat()))
        for g in GROUPS:
            for _ in range(rng.randint(3, 12)):
                day = today - timedelta(days=rng.randint(0, 38))
                con.execute("INSERT INTO units(grp,collected) VALUES(?,?)", (g, day.isoformat()))
            for d in range(1, 61):
                con.execute("INSERT INTO usage VALUES(?,?,?)",
                            ((today - timedelta(days=d)).isoformat(), g, rng.choice([0, 0, 1, 1, 2])))


def cutoff():
    """Units collected on or before this date have expired."""
    return (date.today() - timedelta(days=SHELF_DAYS)).isoformat()


def eligibility(age, weight, last):
    reasons = []
    if not MIN_AGE <= age <= MAX_AGE:
        reasons.append(f"age must be {MIN_AGE}-{MAX_AGE}")
    if weight < MIN_WEIGHT:
        reasons.append(f"weight must be at least {MIN_WEIGHT} kg")
    if last and (date.today() - date.fromisoformat(last)).days < GAP_DAYS:
        reasons.append(f"less than {GAP_DAYS} days since last donation")
    return reasons


def add_donor(name, age, weight, grp, city, phone, last):
    name, last = (name or "").strip(), (last or "").strip()
    if not name or age is None or weight is None or grp not in GROUPS:
        return "Please enter name, age, weight and blood group."
    try:
        if last and date.fromisoformat(last) > date.today():
            return "Last donation date cannot be in the future."
    except ValueError:
        return "Use the date format YYYY-MM-DD."
    with db() as con:
        cur = con.execute("INSERT INTO donors VALUES(NULL,?,?,?,?,?,?,?)",
                          (name, int(age), float(weight), grp, (city or "").strip(),
                           (phone or "").strip(), last or None))
    why = eligibility(int(age), float(weight), last)
    return f"Saved donor #{cur.lastrowid}. " + ("Not eligible: " + "; ".join(why) if why else "Eligible to donate.")


def donate(donor_id):
    with db() as con:
        row = con.execute("SELECT age,weight,last_donation,grp FROM donors WHERE id=?",
                          (int(donor_id or 0),)).fetchone()
        if not row:
            return "Donor ID not found."
        why = eligibility(*row[:3])
        if why:
            return "Donation blocked: " + "; ".join(why)
        today = date.today().isoformat()
        con.execute("INSERT INTO units(grp,collected,status) VALUES(?,?,'available')", (row[3], today))
        con.execute("UPDATE donors SET last_donation=? WHERE id=?", (today, int(donor_id)))
    return f"Added 1 unit of {row[3]}. Screen and test it before any real use."


def issue_blood(patient_grp, qty):
    if patient_grp not in GROUPS or not qty or qty < 1:
        return "Choose a blood group and at least 1 unit."
    qty = int(qty)
    with db() as con:
        picked = []
        for g in COMPATIBLE[patient_grp]:  # exact group first, then oldest units
            picked += con.execute(
                "SELECT id,grp FROM units WHERE grp=? AND status='available' AND collected>? "
                "ORDER BY collected LIMIT ?", (g, cutoff(), qty - len(picked))).fetchall()
            if len(picked) >= qty:
                break
        if len(picked) < qty:
            return f"Only {len(picked)} compatible unit(s) available. Nothing issued; contact donors."
        for unit_id, g in picked:
            con.execute("UPDATE units SET status='issued' WHERE id=?", (unit_id,))
            con.execute("INSERT INTO usage VALUES(?,?,1)", (date.today().isoformat(), g))
    return "Issued: " + ", ".join(f"#{i} ({g})" for i, g in picked) + ". Crossmatch before transfusion."


def match_donors(patient_grp, city):
    """SQL filters eligible, compatible donors and ranks them by score."""
    groups = COMPATIBLE.get(patient_grp, [])
    today = date.today()
    sql = f"""
        SELECT id AS ID, name AS Name, grp AS "Group", city AS City, phone AS Phone,
               ROUND(50 * (grp = ?) + 30 * (LOWER(city) = ?)
                     + 20 * MIN(COALESCE(julianday(?) - julianday(last_donation), 365), 365) / 365.0, 1) AS Score
        FROM donors
        WHERE grp IN ({",".join("?" * len(groups))})
          AND age BETWEEN ? AND ? AND weight >= ?
          AND (last_donation IS NULL OR last_donation <= ?)
        ORDER BY Score DESC"""
    return query(sql, (patient_grp, (city or "").strip().lower(), today.isoformat(), *groups,
                       MIN_AGE, MAX_AGE, MIN_WEIGHT, (today - timedelta(days=GAP_DAYS)).isoformat()))


def forecast():
    """AI part: linear regression on 60 days of usage, predicting the next 7."""
    today = date.today()
    days = [(today - timedelta(days=d)).isoformat() for d in range(60, 0, -1)]
    used = query("SELECT day,grp,SUM(qty) q FROM usage GROUP BY day,grp")
    stock = query("SELECT grp,COUNT(*) n FROM units WHERE status='available' AND collected>? "
                  "GROUP BY grp", (cutoff(),)).set_index("grp")["n"]
    rows = []
    for g in GROUPS:
        series = used[used.grp == g].set_index("day")["q"].reindex(days, fill_value=0)
        model = LinearRegression().fit(np.arange(60).reshape(-1, 1), series.values)
        need = float(np.clip(model.predict(np.arange(60, 67).reshape(-1, 1)), 0, None).sum())
        have = int(stock.get(g, 0))
        status = "CRITICAL" if have < need / 2 else "LOW" if have < need else "OK"
        rows.append({"Group": g, "In stock": have, "7-day forecast": round(need, 1), "Status": status})
    return pd.DataFrame(rows)


def run_gradio():
    import gradio as gr

    with gr.Blocks(title="AI Blood Bank") as demo:
        gr.Markdown("# 🩸 AI Blood Bank\nEducational demo. Not for clinical decisions.")
        with gr.Tab("Dashboard"):
            table = gr.Dataframe(value=forecast)
            gr.Button("Refresh").click(forecast, None, table)
        with gr.Tab("Register donor"):
            inputs = [gr.Textbox(label="Name"), gr.Number(label="Age"), gr.Number(label="Weight (kg)"),
                      gr.Dropdown(GROUPS, label="Blood group"), gr.Textbox(label="City"),
                      gr.Textbox(label="Phone"), gr.Textbox(label="Last donation (YYYY-MM-DD, optional)")]
            button, out = gr.Button("Save"), gr.Textbox(label="Result")
            button.click(add_donor, inputs, out)
        with gr.Tab("Donate / Issue"):
            did, b1 = gr.Number(label="Donor ID"), gr.Button("Record donation")
            grp = gr.Dropdown(GROUPS, label="Patient blood group")
            qty, b2 = gr.Number(label="Units", value=1), gr.Button("Issue blood")
            result = gr.Textbox(label="Result")
            b1.click(donate, did, result)
            b2.click(issue_blood, [grp, qty], result)
        with gr.Tab("Find donors"):
            pg, city = gr.Dropdown(GROUPS, label="Patient blood group"), gr.Textbox(label="City")
            b3, found = gr.Button("Match"), gr.Dataframe()
            b3.click(match_donors, [pg, city], found)
    demo.launch(share=True)


def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="AI Blood Bank", page_icon="🩸", layout="wide")
    st.title("🩸 AI Blood Bank")
    st.caption("Educational demo with sample data. Not for clinical decisions.")
    t1, t2, t3, t4 = st.tabs(["Dashboard", "Register donor", "Donate / Issue", "Find donors"])
    with t2:
        with st.form("donor"):
            args = [st.text_input("Name"), st.number_input("Age", 1, 100, 25),
                    st.number_input("Weight (kg)", 1.0, 250.0, 60.0),
                    st.selectbox("Blood group", GROUPS), st.text_input("City"),
                    st.text_input("Phone"), st.text_input("Last donation (YYYY-MM-DD, optional)")]
            if st.form_submit_button("Save"):
                st.info(add_donor(*args))
    with t3:
        did = st.number_input("Donor ID", min_value=1, step=1)
        if st.button("Record donation"):
            st.info(donate(did))
        grp = st.selectbox("Patient blood group", GROUPS)
        qty = st.number_input("Units", min_value=1, step=1)
        if st.button("Issue blood"):
            st.info(issue_blood(grp, qty))
    with t4:
        pg = st.selectbox("Patient blood group", GROUPS, key="match_grp")
        city = st.text_input("City", key="match_city")
        st.dataframe(match_donors(pg, city), hide_index=True)
    with t1:  # filled last so it reflects actions taken above
        data = forecast()
        st.dataframe(data, hide_index=True)
        st.bar_chart(data.set_index("Group")[["In stock", "7-day forecast"]], stack=False)


def in_streamlit():
    try:
        from streamlit import runtime
        return runtime.exists()
    except ImportError:
        return False


init_db()
if in_streamlit():
    run_streamlit()
elif __name__ == "__main__":
    run_gradio()
