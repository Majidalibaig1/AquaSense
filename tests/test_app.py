"""Run each dashboard page without a browser."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT

PAGES = ["overview", "exploration", "performance", "prediction", "explainability"]


def open_page(name):
    script = f"""
import sys
sys.path[:0] = [r"{ROOT}", r"{ROOT / 'app'}"]
import streamlit as st
real, st.navigation = st.navigation, lambda pages: type("Page", (), {{"run": staticmethod(lambda: None)}})
import importlib, streamlit_app
importlib.reload(streamlit_app)
st.navigation = real
streamlit_app.{name}()
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    assert open_page(page).title


def text(app):
    return " ".join(x.value for x in [*app.warning, *app.info, *app.error, *app.caption])


def test_prediction_never_claims_safety():
    app = open_page("prediction")
    assert "cannot tell you whether water is safe" in text(app)
    app.number_input(key="turbidity_ntu").set_value(1.0).run()
    assert "No alert" in text(app) and "**not** mean the water is safe" in text(app)
    assert "blind spot" in text(app)


def test_prediction_handles_missing_and_foreign_input():
    app = open_page("prediction")
    app.radio(key="place").set_value("Somewhere else").run()
    assert "failed its test in Indiana" in text(app)
    app.number_input(key="turbidity_ntu").set_value(None).run()
    assert not app.exception and "Turbidity is required" in text(app)


def test_examples_fill_the_form():
    app = open_page("prediction")
    app.button[1].click().run()
    assert not app.exception
    assert app.number_input(key="turbidity_ntu").value == pytest.approx(6.45)
    assert app.metric[0].value == "6%"
