"""AquaSense dashboard.   Run from the repository root:  streamlit run app/streamlit_app.py"""
import json
import sys
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import CHOICE, LIMITS, Predictor  # noqa: E402

RESULTS, FIGURES = ROOT / "reports" / "results", ROOT / "reports" / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
STATE_COLOR = alt.Color("state:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Virginia", "Indiana"], range=[BLUE, ORANGE]))
LABELS = {"turbidity_ntu": "Turbidity (NTU)", "temperature_c": "Water temperature (°C)", "ph": "pH",
          "dissolved_oxygen_mgl": "Dissolved oxygen (mg/L)", "conductance_uscm": "Conductance (µS/cm)"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PERCENT = alt.Axis(format="%")


@st.cache_data
def results(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


@st.cache_resource
def predictor():
    return Predictor()


def final_test(test, model="final"):
    t = results("final_test_results")
    return t[(t["model"] == model) & (t["test"] == test)].iloc[0]


def show(chart, height=320):
    st.altair_chart(chart.properties(height=height), width="stretch")


def safety_note():
    st.caption("**Not a safety tool.** AquaSense estimates whether one stream sample exceeds 410 *E. coli* per "
               "100 mL. It is not a laboratory test or a regulatory decision, and it never shows that water is "
               "safe to drink or swim in.")


# ---------- pages ----------

def overview():
    st.title("AquaSense")
    st.subheader("Can routine stream readings tell us which samples to test for *E. coli* first?")
    st.write("A laboratory *E. coli* test takes about a day. A field meter gives turbidity, temperature, pH, "
             "oxygen and conductance in minutes. AquaSense tests how far those quick readings can go.")
    v = final_test("Virginia 2025")
    a, b, c = st.columns(3)
    a.metric("Exceedances caught", f"{v['recall']:.0%}", border=True,
             help="Recall on Virginia 2025 samples, which were not used to build the model. The target was 80%.")
    b.metric("Alerts that were right", f"{v['precision']:.0%}", border=True, help="Precision, same samples")
    c.metric("Samples raising an alert", f"{v['alert_share']:.0%}", border=True)
    st.caption(f"Virginia 2025 test: {v['rows']:,} samples, {v['rate']:.0%} above 410.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### What it can do\n"
                    "- Help decide which Virginia stream samples to test first\n"
                    "- Show which readings moved a prediction\n"
                    "- Give probabilities that matched what happened in Virginia in 2025")
    with right:
        st.markdown("#### What it cannot do\n"
                    "- Replace a laboratory test or clear a site as safe\n"
                    "- Reliably detect contamination in clear water\n"
                    "- Work in another state without local data: it failed in Indiana")
    st.markdown("#### How it was built")
    st.markdown("1. **Data:** public records from the Water Quality Portal, 2021 to 2025, for streams in Virginia "
                "and Indiana.\n"
                "2. **Label:** 1 if *E. coli* is above 410 per 100 mL, a level from EPA's 2012 criteria for "
                "recreational water. Applied to single samples here, it is a research label and not a violation "
                "test.\n"
                "3. **Validation:** models were scored on stations *and* years they had never seen.\n"
                "4. **Final test:** the model and alert level were locked, then tested once on Virginia 2025 and "
                "Indiana.")
    st.markdown("Source: Water Quality Portal, <https://doi.org/10.5066/P9QRKUVJ>")


def exploration():
    st.title("Exploratory analysis")
    st.write("Freshwater stream samples from 2021 to 2024, the years used to build the model.")
    a, b = st.columns(2)
    states = a.multiselect("State", ["Virginia", "Indiana"], default=["Virginia", "Indiana"])
    years = b.multiselect("Year", [2021, 2022, 2023, 2024], default=[2021, 2022, 2023, 2024])
    if not states or not years:
        st.info("Choose at least one state and one year.")
        return

    def pick(name):
        t = results(name)
        return t[t["state"].isin(states) & t["year"].isin(years)]

    def rate(t, keys):
        return t.groupby(keys, as_index=False)[["samples", "exceed"]].sum().assign(
            rate=lambda d: d["exceed"] / d["samples"])

    months = pick("dashboard_months")
    for column, state in zip(st.columns(2), states):
        d = months[months["state"] == state]
        column.metric(f"{state}: samples above 410", f"{d['exceed'].sum() / d['samples'].sum():.1%}",
                      border=True, help=f"{d['exceed'].sum():,} of {d['samples'].sum():,} samples")

    st.markdown("#### How often do samples exceed 410, by reading?")
    reading = st.selectbox("Reading", list(LABELS), format_func=LABELS.get)
    levels = pick("dashboard_levels")
    d = rate(levels[levels["reading"] == reading], ["state", "group", "middle"])
    log = reading in ("turbidity_ntu", "conductance_uscm")
    show(alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
        x=alt.X("middle:Q", title=f"{LABELS[reading]}{', log scale' if log else ''}",
                scale=alt.Scale(type="log" if log else "linear", zero=False, nice=False, padding=15)),
        y=alt.Y("rate:Q", title="Samples above 410", axis=PERCENT, scale=alt.Scale(domainMin=0)),
        color=STATE_COLOR,
        tooltip=[alt.Tooltip("state:N", title="State"), alt.Tooltip("middle:Q", title=LABELS[reading]),
                 alt.Tooltip("rate:Q", format=".1%", title="Above 410"),
                 alt.Tooltip("samples:Q", format=",", title="Samples")]))
    st.caption("Each point is one tenth of a state's samples, placed at its middle reading. This shows an "
               "association, not a cause.")

    st.markdown("#### By month")
    d = rate(months, ["state", "month"]).assign(name=lambda t: t["month"].map(lambda m: MONTHS[m - 1]))
    show(alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
        x=alt.X("name:N", sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title="Samples above 410", axis=PERCENT, scale=alt.Scale(domainMin=0)),
        color=STATE_COLOR,
        tooltip=[alt.Tooltip("state:N", title="State"), alt.Tooltip("name:N", title="Month"),
                 alt.Tooltip("rate:Q", format=".1%", title="Above 410"),
                 alt.Tooltip("samples:Q", format=",", title="Samples")]))
    st.caption("Select single years to see how much the pattern changes. December in Virginia ranged from 3% "
               "(2021) to 37% (2023).")

    st.markdown("#### Where were the samples taken?")
    state = st.segmented_control("Map", states, default=states[0], label_visibility="collapsed") or states[0]
    s = results("dashboard_stations")
    s = s[(s["state"] == state) & (s["samples"] >= 5)].assign(rate=lambda t: t["exceed"] / t["samples"])
    show(alt.Chart(s).mark_circle(size=45, opacity=.85).encode(
        x=alt.X("longitude:Q", scale=alt.Scale(zero=False), title="Longitude"),
        y=alt.Y("latitude:Q", scale=alt.Scale(zero=False), title="Latitude"),
        color=alt.Color("rate:Q", title="Above 410", legend=alt.Legend(format="%"),
                        scale=alt.Scale(range=["#d6e6fa", BLUE, "#0c2f5c"], domain=[0, .5, 1])),
        tooltip=[alt.Tooltip("station_id:N", title="Station"), alt.Tooltip("rate:Q", format=".0%", title="Above 410"),
                 alt.Tooltip("samples:Q", title="Samples")]), 400)
    st.caption(f"{len(s):,} {state} stations with at least 5 samples, all four years.")


def performance():
    st.title("Model performance")
    st.markdown("#### Comparing the models")
    inputs = st.segmented_control("Inputs", ["With turbidity", "Without turbidity"], default="With turbidity",
                                  label_visibility="collapsed") or "With turbidity"
    m = results("cv_fold_metrics")
    m = m[m["features"] == ("turbidity" if inputs == "With turbidity" else "core")]
    m = m.groupby(["model", "variant"], as_index=False)[["pr_auc", "roc_auc"]].mean()
    m["name"] = m["model"] + m["variant"].map({"default": " (default)", "tuned": " (tuned)", "baseline": ""})
    m["kind"] = m["variant"].map(lambda v: "Simple baseline" if v == "baseline" else "Model")
    guess = m.loc[m["model"] == "Class share only", "pr_auc"].item()
    m = m[m["model"] != "Class share only"].sort_values("pr_auc", ascending=False)
    bars = alt.Chart(m).mark_bar(size=15, cornerRadiusEnd=4).encode(
        x=alt.X("pr_auc:Q", title="Precision-recall AUC, higher is better", scale=alt.Scale(domain=[0, .7])),
        y=alt.Y("name:N", sort=m["name"].tolist(), title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Model", "Simple baseline"], range=[BLUE, "#a3a3a3"])),
        tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip("pr_auc:Q", format=".3f", title="PR-AUC"),
                 alt.Tooltip("roc_auc:Q", format=".3f", title="ROC-AUC")])
    show(bars + bars.mark_text(align="left", dx=5, color=GRAY).encode(text=alt.Text("pr_auc:Q", format=".3f"),
                                                                      color=alt.value(GRAY)), 27 * len(m) + 60)
    st.caption(f"Average over 12 folds with new stations and a new year, 2021 to 2024. Guessing would score about "
               f"{guess:.2f}. The two sets of inputs use different samples.")
    st.markdown("**Chosen model:** logistic regression with turbidity. It matched the more complex models and is "
                "the easiest to explain.")

    st.markdown("#### The final model on data it had never seen")
    test = st.segmented_control("Test", ["Virginia 2025", "Indiana"], default="Virginia 2025",
                                label_visibility="collapsed") or "Virginia 2025"
    r = final_test(test)
    for column, (name, key) in zip(st.columns(4), {"Caught (recall)": "recall", "Right alerts (precision)": "precision",
                                                   "PR-AUC": "pr_auc", "ROC-AUC": "roc_auc"}.items()):
        fmt = "{:.2f}".format if "auc" in key else "{:.0%}".format
        extra = f"95% interval {fmt(r[key + '_low'])} to {fmt(r[key + '_high'])}" if key + "_low" in r else None
        column.metric(name, fmt(r[key]), border=True, help=extra)
    if test == "Indiana":
        st.warning(f"The model does not transfer to Indiana. It raises an alert on {r['alert_share']:.0%} of "
                   "samples, and its probabilities are wrong there.")
    else:
        st.info(f"The model caught {r['recall']:.0%} of exceedances, below its 80% target. Its probabilities were "
                f"accurate on average: {r['mean_predicted']:.1%} predicted, {(r['tp'] + r['fn']) / r['rows']:.1%} observed.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        st.table(pd.DataFrame({"No alert": [f"{r['tn']:,.0f} correct", f"{r['fn']:,.0f} missed"],
                               "Alert": [f"{r['fp']:,.0f} false alarms", f"{r['tp']:,.0f} caught"]},
                              index=["410 or below", "Above 410"]))
    with right:
        st.markdown("**Classification report**")
        npv = r["tn"] / (r["tn"] + r["fn"])
        st.table(pd.DataFrame({
            "Precision": [npv, r["precision"]], "Recall": [r["specificity"], r["recall"]],
            "F1": [2 * npv * r["specificity"] / (npv + r["specificity"]), r["f1"]],
            "Samples": [r["tn"] + r["fp"], r["tp"] + r["fn"]]}, index=["410 or below", "Above 410"]
        ).style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}", "Samples": "{:,.0f}"}))
    st.caption(f"Accuracy is {r['accuracy']:.0%}. Always answering \"410 or below\" would score {1 - r['rate']:.0%} "
               "and catch nothing, which is why accuracy was not used to choose the model.")
    with st.expander("Precision-recall curves and calibration"):
        st.image(FIGURES / "09_final_performance.png")

    st.markdown("#### What if the alert level were different?")
    t = results("dashboard_thresholds")
    level = st.slider("Raise an alert when the predicted chance is at least", 2, 80, 12, format="%d%%")
    row = t.iloc[(t["threshold"] - level / 100).abs().argmin()]
    for column, (name, key) in zip(st.columns(3), {"Exceedances caught": "recall", "Alerts that were right": "precision",
                                                   "Samples raising an alert": "alert_share"}.items()):
        column.metric(name, f"{row[key]:.0%}", border=True)
    st.caption("For illustration, on held-out development data (2021 to 2024). The alert level actually used, "
               f"{json.loads(CHOICE.read_text())['final']['threshold']:.1%}, was locked before the final test.")


EXAMPLES = {  # three real Virginia samples from 2025, chosen by fixed rules in Phase 7
    "Caught (lab: 581)": "Caught (middle score)", "Missed (lab: 6,294)": "Missed (highest E. coli)",
    "False alarm (lab: 211)": "False alarm (highest score)"}
FIELDS = {"turbidity_ntu": (.5, "%.2f"), "temperature_c": (.5, "%.1f"), "ph": (.1, "%.2f"),
          "dissolved_oxygen_mgl": (.1, "%.2f"), "conductance_uscm": (10., "%.0f")}
TYPICAL = {"turbidity_ntu": 12., "temperature_c": 22., "ph": 7.4, "dissolved_oxygen_mgl": 7.5,
           "conductance_uscm": 180., "day": date(2025, 7, 15), "place": "Virginia"}


def load_example(name):
    row = results("dashboard_examples").set_index("example").loc[EXAMPLES[name]]
    for c in FIELDS:
        st.session_state[c] = float(row[c])
    st.session_state["day"], st.session_state["place"] = date.fromisoformat(row["date"]), "Virginia"


def prediction():
    st.title("Try a prediction")
    st.error("**This cannot tell you whether water is safe.** It estimates one laboratory result from field "
             "readings, and in 2025 it missed about one in four samples above the limit. Never use it to decide "
             "about drinking or swimming.", icon=":material/warning:")
    for key, value in TYPICAL.items():
        st.session_state.setdefault(key, value)

    st.write("Enter readings, or load a real Virginia sample from 2025:")
    for column, name in zip(st.columns(3), EXAMPLES):
        column.button(name, on_click=load_example, args=(name,), width="stretch")

    left, right = st.columns([2, 3], gap="large")
    with left:
        place = st.radio("Stream location", ["Virginia", "Somewhere else"], key="place", horizontal=True)
        day = st.date_input("Sampling date", key="day")
        values = {}
        for c, (step, fmt) in FIELDS.items():  # value=None: a cleared field stays empty, not zero
            low, high = LIMITS[c]
            values[c] = st.number_input(LABELS[c], float(low), float(high), value=None, step=step, format=fmt, key=c,
                                        help="Required" if c == "turbidity_ntu" else "Leave empty if not measured")
    with right:
        try:
            r = predictor().predict(values, day)
        except (ValueError, TypeError) as error:
            st.info(str(error))
            return
        st.metric("Chance that *E. coli* exceeds 410 per 100 mL", f"{r.probability:.0%}", border=True)
        if r.alert:
            st.warning(f"**Alert: test this sample first.** The alert level is {r.threshold:.0%}. It is set low on "
                       "purpose, so about two in three alerts are false alarms.")
        else:
            st.info(f"**No alert** (below {r.threshold:.0%}). This means lower priority for testing. It does "
                    "**not** mean the water is safe.")
        if place != "Virginia":
            st.warning("The model failed its test in Indiana, so do not rely on this number outside Virginia.")
        else:
            s = results("dashboard_similar")
            near = s[(s["low"] <= r.probability) & (r.probability <= s["high"])].iloc[0]
            st.caption(f"Of {near['samples']:,.0f} held-out samples with predictions between {near['low']:.1%} and "
                       f"{near['high']:.1%}, {near['exceed'] / near['samples']:.0%} exceeded 410.")
        for w in r.warnings:
            st.caption(f":material/info: {w}")

        st.markdown("**What moved this prediction**")
        d = r.contributions.rename("push").rename_axis("input").reset_index()
        d["effect"] = d["push"].map(lambda x: "Raises" if x > 0 else "Lowers")
        reach = max(1.5, d["push"].abs().max() * 1.1)
        show(alt.Chart(d).mark_bar(size=16).encode(
            x=alt.X("push:Q", title="Change in log-odds from an average sample",
                    scale=alt.Scale(domain=[-reach, reach])),
            y=alt.Y("input:N", title=None, axis=alt.Axis(labelLimit=220),
                    sort=d.sort_values("push", ascending=False)["input"].tolist()),
            color=alt.Color("effect:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Raises", "Lowers"], range=[ORANGE, BLUE])),
            tooltip=[alt.Tooltip("input:N", title="Input"), alt.Tooltip("push:Q", format="+.2f", title="Log-odds")]), 290)
        st.caption("This describes the model, not the cause of any contamination. Temperature, season and oxygen "
                   "are combined because their separate effects largely cancel.")


def explainability():
    st.title("What does the model rely on?")
    st.write("Mostly turbidity. These methods describe the model. They do **not** show what causes contamination.")
    st.markdown("#### How much is lost without each input?")
    method = st.segmented_control("Method", ["Removed and refitted", "Shuffled"], default="Removed and refitted",
                                  label_visibility="collapsed") or "Removed and refitted"
    t = results("importance_folds")
    t = t[(t["model"] == "LR") & (t["method"] == ("shuffled" if method == "Shuffled" else "refitted without"))]
    t = t.sort_values("mean", ascending=False)
    order = t["group"].tolist()
    bars = alt.Chart(t).mark_bar(size=18, color=BLUE, cornerRadiusEnd=4).encode(
        x=alt.X("mean:Q", title="Loss of precision-recall AUC", scale=alt.Scale(domain=[-.02, .5])),
        y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=[alt.Tooltip("group:N", title="Input"), alt.Tooltip("mean:Q", format=".3f", title="Mean loss"),
                 alt.Tooltip("min:Q", format=".3f", title="Lowest fold"),
                 alt.Tooltip("max:Q", format=".3f", title="Highest fold")])
    show(bars + alt.Chart(t.assign(at=t["mean"].clip(lower=0))).mark_text(align="left", dx=5, color=GRAY).encode(
        x="at:Q", y=alt.Y("group:N", sort=order),
        text=alt.Text("mean:Q", format=".3f")), 280)
    st.caption("Shuffling season alone creates impossible samples, such as January dates with July temperatures, "
               "which overstates it. Refitting is the better guide to what an input is worth.")

    st.markdown("#### SHAP values: what pushed each 2025 prediction?")
    st.image(FIGURES / "13_shap_summary.png")
    st.write("Temperature and season look as important as turbidity, but they pull in opposite directions and mostly "
             "cancel. The bottom row shows their combined effect with oxygen.")
    st.markdown("#### How turbidity changes the prediction")
    st.image(FIGURES / "14_turbidity_effect.png")

    st.markdown("#### Does this hold across years, seasons and states?")
    s = results("permutation_by_subset").rename(columns={"Unnamed: 0": "Samples"}).set_index("Samples")
    st.dataframe(s.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0, vmax=.7), width="stretch")
    st.caption("Loss of precision-recall AUC when each input is shuffled. Turbidity comes first everywhere, but it "
               "helps much less in Indiana. The model was trained on Virginia 2021 to 2024.")


st.set_page_config("AquaSense", ":material/water_drop:", layout="wide")
page = st.navigation([st.Page(overview, title="Overview", icon=":material/home:", default=True),
                      st.Page(exploration, title="Exploratory analysis", icon=":material/bar_chart:"),
                      st.Page(performance, title="Model performance", icon=":material/speed:"),
                      st.Page(prediction, title="Prediction", icon=":material/science:"),
                      st.Page(explainability, title="Explainability", icon=":material/search:")])
page.run()
st.divider()
safety_note()
