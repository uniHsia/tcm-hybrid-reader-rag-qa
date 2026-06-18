"""Centralized CSS for the Streamlit product interface."""

from __future__ import annotations

import streamlit as st


def inject_theme() -> None:
    """Inject product-grade CSS for the Streamlit app."""

    st.markdown(
        """
<style>
:root {
  --color-primary: #2F7D55;
  --color-primary-dark: #195C3A;
  --color-primary-light: #E9F5EE;
  --color-bg: #F7F5EF;
  --color-card: rgba(255, 255, 255, 0.86);
  --color-border: rgba(25, 92, 58, 0.12);
  --color-gold: #B9852E;
  --color-warning-bg: #FFF8E6;
  --color-warning-border: #E7C16A;
  --color-text: #1F2A24;
  --color-muted: #68756D;
  --ink: var(--color-text);
  --muted: var(--color-muted);
  --line: var(--color-border);
  --paper: var(--color-bg);
  --paper-2: #F1F7F2;
  --green: var(--color-primary);
  --green-2: #3D9A68;
  --green-soft: var(--color-primary-light);
  --gold: var(--color-gold);
  --warning: var(--color-warning-bg);
  --danger: #C7655F;
}

.stApp {
  background:
    radial-gradient(circle at 16% 8%, rgba(47,125,85,0.07), transparent 28%),
    radial-gradient(circle at 88% 26%, rgba(185,133,46,0.08), transparent 24%),
    linear-gradient(135deg, #F7F5EF 0%, #EEF6EF 100%);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  font-size: 15.5px;
}

header[data-testid="stHeader"] {
  display: none;
}

div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
div[data-testid="stStatusWidget"] {
  display: none !important;
}

.block-container,
div[data-testid="stMainBlockContainer"] {
  max-width: 1520px !important;
  padding: 40px 28px 48px !important;
  overflow-x: hidden;
}

section[data-testid="stMain"] {
  overflow-x: hidden;
}

section[data-testid="stSidebar"] {
  width: 248px !important;
  background: linear-gradient(180deg, rgba(255,255,255,0.82), rgba(246,250,246,0.86));
  border-right: 1px solid rgba(25, 92, 58, 0.10);
  box-shadow: 10px 0 28px rgba(30, 55, 40, 0.04);
}

section[data-testid="stSidebar"] > div {
  width: 248px !important;
  padding: 22px 16px 18px;
}

section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
  gap: 0.48rem !important;
}

section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(div.stButton) {
  margin: 0 0 5px !important;
}

section[data-testid="stSidebar"] div.stButton {
  margin: 0 !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 18px;
  border-color: var(--color-border);
  box-shadow: 0 12px 30px rgba(26, 44, 34, 0.07);
  background: var(--color-card);
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.query-panel) {
  border-radius: 18px;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.answer-card-marker) {
  border-radius: 20px;
  box-shadow: 0 18px 44px rgba(24, 42, 32, 0.08);
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.right-panel-card-marker) {
  border-radius: 18px;
  box-shadow: 0 10px 28px rgba(24, 42, 32, 0.06);
}

.product-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  min-height: 86px;
  padding: 0 2px 30px;
  margin-top: 0;
  position: relative;
  z-index: 1;
}

.brand-wrap {
  display: flex;
  align-items: center;
  gap: 14px;
  min-width: 0;
}

.brand-logo {
  width: 44px;
  height: 44px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  flex: 0 0 auto;
  color: white;
  font-weight: 850;
  font-size: 20px;
  background: radial-gradient(circle at 38% 28%, #7fc097, #2f7d55 58%, #205a3d);
  box-shadow: 0 12px 28px rgba(47, 125, 85, 0.22);
}

.brand-title {
  font-size: 28px;
  font-weight: 850;
  letter-spacing: 0.04em;
  color: #17241d;
  white-space: nowrap;
  line-height: 1.25;
}

.brand-subtitle {
  margin-top: 5px;
  color: var(--muted);
  font-size: 13px;
}

.top-status {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  justify-content: flex-end;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border-radius: 999px;
  padding: 7px 11px;
  color: var(--green);
  background: var(--green-soft);
  border: 1px solid #d5eadc;
  font-size: 13px;
  font-weight: 700;
}

.app-sidebar {
  width: 100%;
}

.sidebar-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  height: 64px;
  margin: 0 0 12px;
  padding: 0 2px;
}

.sidebar-logo {
  width: 46px;
  height: 46px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  color: white;
  background: radial-gradient(circle at 35% 25%, #7bc694, var(--green) 58%, #1f5b3d);
  font-weight: 850;
  box-shadow: 0 8px 20px rgba(47, 125, 85, 0.2);
}

.sidebar-title {
  font-weight: 850;
  color: #1c2a23;
  font-size: 17.5px;
  white-space: nowrap;
}

.small-muted {
  color: var(--muted);
  font-size: 12.5px;
}

.sidebar-status {
  margin-top: 18px;
  padding: 13px;
  border-radius: 16px;
  background: rgba(255,255,255,0.76);
  border: 1px solid var(--line);
}

section[data-testid="stSidebar"] div.stButton > button {
  width: 100%;
  justify-content: flex-start;
  text-align: left;
  min-height: 46px;
  border-radius: 14px;
  border: 0;
  box-shadow: none;
  padding: 0 14px 0 17px;
  font-size: 16.5px;
  font-weight: 750;
  letter-spacing: 0.01em;
}

section[data-testid="stSidebar"] div.stButton > button p {
  font-size: 16.5px !important;
  font-weight: 750 !important;
  line-height: 1.25 !important;
}

section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
  background: transparent;
  color: #26342c;
}

section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
  background: rgba(237, 247, 241, 0.9);
  color: var(--green);
  box-shadow: inset 4px 0 0 rgba(47, 125, 85, 0.20);
}

section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
  background: linear-gradient(90deg, rgba(47,128,87,0.14), rgba(47,128,87,0.05));
  color: var(--green);
  font-weight: 850;
  box-shadow: inset 4px 0 0 var(--green), inset 0 0 0 1px rgba(184, 222, 200, 0.72);
  padding-left: 19px;
}

section[data-testid="stSidebar"] div.stButton > button[kind="primary"] p {
  color: var(--green) !important;
  font-weight: 850 !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.param-card-marker) {
  margin-top: 12px;
  padding: 14px 14px 12px !important;
  border: 1px solid rgba(227,232,226,0.95);
  border-radius: 16px;
  background: rgba(255,255,255,0.78);
  box-shadow: 0 8px 20px rgba(26,44,34,0.045);
}

.param-card-marker {
  display: none;
}

.param-title {
  font-size: 17px;
  line-height: 1.2;
  font-weight: 850;
  color: #20342a;
  margin: 0 0 8px;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.param-card-marker) div[data-testid="stVerticalBlock"] {
  gap: 0.44rem !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.param-card-marker) label,
div[data-testid="stVerticalBlockBorderWrapper"]:has(.param-card-marker) p {
  color: #324339;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.param-card-marker) [role="radiogroup"] label p {
  font-size: 14px;
}

.status-row {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  margin: 7px 0;
  font-size: 12px;
}

.status-row b {
  color: var(--ink);
  font-weight: 750;
}

.query-panel {
  padding: 22px;
}

.query-panel div[data-testid="stHorizontalBlock"] {
  align-items: center;
}

.query-panel textarea {
  min-height: 112px !important;
  font-size: 26px !important;
  line-height: 1.55 !important;
  color: #1f2a24 !important;
  font-weight: 600 !important;
}

.source-chip-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-top: 9px;
}

.scope-chip {
  min-height: 34px;
  display: inline-flex;
  align-items: center;
  padding: 0 12px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: #fff;
  color: #4c5b52;
  font-size: 13px;
  font-weight: 700;
}

.scope-chip.active {
  color: var(--green);
  background: var(--green-soft);
  border-color: #b8dec8;
}

.section-heading {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin: 18px 0 14px;
}

.section-heading h3 {
  margin: 0;
  color: #20342a;
  font-size: 21px;
}

.answer-card-marker,
.right-panel-card-marker {
  display: none;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.answer-card-marker) h3 {
  font-size: 22px;
  color: #20342a;
}

.answer-section-title {
  margin-top: 18px;
  margin-bottom: 8px;
  color: #8b5b1a;
  font-weight: 850;
  font-size: 18px;
}

.answer-text {
  line-height: 1.9;
  color: #243129;
  font-size: 18px;
}

.citation-pill {
  display: inline-block;
  min-height: 32px;
  line-height: 20px;
  margin: 6px 8px 3px 0;
  padding: 6px 12px;
  border-radius: 8px;
  color: var(--green);
  background: #f2faf5;
  border: 1px solid #b9dbc7;
  font-weight: 800;
  font-size: 13px;
}

.meta-line {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 14px;
  color: var(--muted);
  font-size: 13px;
}

.safe-note {
  padding: 14px 18px;
  border-radius: 14px;
  background: var(--warning);
  border: 1px solid var(--color-warning-border);
  color: #76530f;
  line-height: 1.7;
  font-size: 16.5px;
}

.reader-card {
  margin-top: 18px;
  padding: 16px 18px;
  border-radius: 16px;
  border: 1px solid rgba(47, 125, 85, 0.14);
  background: rgba(248, 252, 249, 0.9);
}

.reader-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  color: var(--muted);
  font-size: 14px;
}

.reader-status {
  display: inline-flex;
  align-items: center;
  padding: 5px 10px;
  border-radius: 999px;
  font-weight: 850;
  font-size: 12.5px;
}

.reader-status.enabled {
  color: var(--green);
  background: var(--green-soft);
  border: 1px solid #b8dec8;
}

.reader-status.disabled {
  color: #8b5b1a;
  background: var(--warning);
  border: 1px solid var(--color-warning-border);
}

.reader-source {
  margin-top: 12px;
  padding: 12px 14px;
  border-radius: 12px;
  background: rgba(255,255,255,0.8);
  color: #425047;
  line-height: 1.76;
  font-size: 16px;
}

.source-badge {
  display: inline-block;
  border: 1px solid;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 800;
}

.evidence-card {
  padding: 20px;
  border: 1px solid var(--line);
  border-radius: 18px;
  background: rgba(255,255,255,0.86);
  box-shadow: 0 8px 22px rgba(28, 44, 36, 0.05);
  margin-bottom: 16px;
}

.evidence-header {
  display: grid;
  grid-template-columns: auto 1fr auto;
  align-items: center;
  gap: 10px;
}

.rank-box {
  width: 32px;
  height: 32px;
  display: grid;
  place-items: center;
  border-radius: 9px;
  color: white;
  background: linear-gradient(135deg, #c29448, #dfbd7b);
  font-weight: 850;
}

.evidence-title {
  font-weight: 850;
  color: #21332a;
  font-size: 16px;
  min-width: 0;
}

.score-grid {
  display: grid;
  grid-template-columns: 1.2fr 1fr 1fr;
  gap: 10px;
  margin: 14px 0;
}

.score-box {
  border-radius: 12px;
  border: 1px solid #edf0ed;
  background: #fbfcfb;
  padding: 10px 11px;
}

.score-box span {
  display: block;
  color: var(--muted);
  font-size: 12px;
  margin-bottom: 2px;
}

.score-box b {
  color: var(--green);
  font-size: 14px;
}

.evidence-content {
  color: #334139;
  line-height: 1.82;
  font-size: 16.5px;
}

.right-title {
  font-weight: 850;
  color: #8b5b1a;
  margin-bottom: 12px;
  font-size: 16px;
}

.info-row {
  display: grid;
  grid-template-columns: 92px 1fr;
  gap: 8px;
  padding: 6px 0;
  font-size: 13.5px;
}

.info-row span:first-child {
  color: var(--muted);
}

.info-row span:last-child {
  text-align: right;
  color: var(--ink);
  font-weight: 750;
}

.bar-label {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  margin-top: 10px;
  color: #3a473f;
  font-size: 13.5px;
}

.bar-track {
  height: 8px;
  border-radius: 999px;
  background: #edf1ed;
  overflow: hidden;
  margin-top: 5px;
}

.bar-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--green), #7cc795);
}

.empty-state {
  padding: 34px 22px;
  text-align: center;
  border: 1px dashed #cbd8ce;
  border-radius: 16px;
  background: rgba(255,255,255,0.62);
}

.empty-title {
  font-weight: 850;
  color: #2d3c33;
  margin-bottom: 8px;
}

.empty-desc {
  color: var(--muted);
  font-size: 14px;
}

.footer-note {
  color: var(--muted);
  font-size: 12px;
  padding-top: 8px;
}

div.stButton > button {
  border-radius: 12px;
  font-weight: 750;
  border: 1px solid #d9e4db;
  min-height: 42px;
  font-size: 15px;
}

div.stButton > button[kind="primary"] {
  border-color: var(--green);
  background: linear-gradient(135deg, var(--green), #256844);
  color: white;
  box-shadow: 0 10px 24px rgba(47, 125, 85, 0.18);
  min-height: 46px;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.query-panel) div.stButton > button[kind="primary"] {
  min-height: 46px;
}

textarea, input, div[data-baseweb="select"] > div {
  border-radius: 12px !important;
}

input[type="radio"] {
  accent-color: var(--green);
}

input[type="checkbox"] {
  accent-color: var(--green);
}

div[data-baseweb="slider"] div[role="slider"] {
  background-color: var(--green) !important;
}

@media (max-width: 1160px) {
  .product-header {
    align-items: flex-start;
    flex-direction: column;
  }
  .top-status {
    justify-content: flex-start;
  }
}
</style>
        """,
        unsafe_allow_html=True,
    )
